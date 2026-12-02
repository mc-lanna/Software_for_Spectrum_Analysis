"""Processamento experimental: do sinal bruto aos conjuntos calibrados.

Versão 0.2 compacta: seções comentadas em português; cálculos preservados.
"""
from __future__ import annotations

# Dependências externas e módulos internos consolidados.
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.ndimage import percentile_filter
from scipy.optimize import least_squares
from scipy.optimize import minimize_scalar
from scipy.signal import find_peaks
from scipy.signal import peak_widths
from scipy.signal import savgol_filter
from scipy.signal import correlate
from scipy.signal import detrend
from scipy.interpolate import PchipInterpolator


# ============================================================================
# Calibração de Fabry–Perot e modulação: Airy global e médias das rampas
# ============================================================================

# Ajuste GLOBAL de Airy para a familia de ressonancias principais.
#
# As ressonancias principais sao detectadas e usadas SOMENTE para obter
# boas condicoes iniciais e definir quais amostras entram na otimizacao.
# O resultado definitivo do FP e UM unico ajuste de Airy com parametros
# compartilhados: A, r, fsr (em V), phi, c2, atraso, offset e slope.
# Modulacao senoidal: gain, f, pzt e off (outro ajuste global).
#
# O FSR_MHZ externo e fixo e determina apenas a escala de frequencias em MHz.
# Cuidado: r e refletividade EFETIVA do modelo, nao medida independente dos
# espelhos; fase phi depende da origem do eixo x centrado e da regiao escolhida.


FSR_MHZ = 880.0
N_PEAKS_HINT = 5  # FSRs em uma rampa COMPLETA (pode haver N+1 picos)


# Estrutura compacta para parâmetros, R² e convergência do ajuste de calibração.
@dataclass
class FitSummary:
    best_values: dict
    r2: float
    success: bool = True


def mod_model(t, gain, f, pzt, off):
    """Senoide eletrica. t em segundos, relativa ao inicio da selecao."""
    return gain * np.sin(2 * np.pi * f * t + pzt) + off


# Derivada temporal da modulação senoidal, usada para identificar o sentido das rampas.
def mod_derivative(t, gain, f, pzt, off):
    return gain * 2 * np.pi * f * np.cos(2 * np.pi * f * t + pzt)


# Estima a dispersão de forma robusta diante de valores extremos.
def _robust_rms(y):
    v = np.asarray(y)
    return 1.4826 * np.median(np.abs(v - np.median(v)))


def fit_mod(t, m):
    """Estima a frequencia REAL da modulacao em cada RUN (nunca usa o cabecalho).

    Usa espectro de Fourier da forma de onda medida para localizar candidatos,
    depois refina a senoide por minimos quadrados. O intervalo pesquisado e
    determinado pela duracao e taxa de amostragem, nao por 1500/2000 Hz fixos.
    """
    t = np.asarray(t, float).ravel()
    m = np.asarray(m, float).ravel()
    if len(t) != len(m) or len(t) < 100 or not np.all(np.diff(t)>0):
        raise ValueError('Modulacao: vetor temporal invalido ou amostras insuficientes.')
    if not np.all(np.isfinite(m)):
        raise ValueError('Modulacao contem valores nao finitos.')
    ti = t-t[0]
    duration = float(ti[-1]-ti[0])
    if duration < 1e-4:
        raise ValueError('Regiao curta demais para ajustar a modulacao.')

    step = max(1, len(t)//4500)
    ts = ti[::step]
    ms = gaussian_filter1d(m, 2)[::step]
    dt = float(np.median(np.diff(ts)))
    min_freq = max(20.0, 2.2/duration)  # pelo menos ~2 ciclos observados
    max_freq = min(20000.0, 0.40/dt)
    if max_freq <= min_freq:
        raise ValueError('Taxa ou duracao de aquisicao insuficiente para estimar a modulacao.')

    # FFT com zero padding: varredura ampla e independente do valor do cabecalho.
    # Remove offset e deriva lenta ANTES da FFT; o fit final tem offset proprio.
    trend = np.polyval(np.polyfit(ts, ms, 1), ts)
    window = np.hanning(len(ms))
    nfft = 1 << int(np.ceil(np.log2(8*len(ms))))
    spectrum = np.abs(np.fft.rfft((ms-trend)*window, n=nfft))
    frequencies = np.fft.rfftfreq(nfft, d=dt)
    allowed = (frequencies >= min_freq) & (frequencies <= max_freq)
    locations = np.flatnonzero(allowed)
    if not len(locations):
        raise RuntimeError('Nao foi possivel pesquisar a frequencia da modulacao.')
    peaks, _ = find_peaks(spectrum)
    peaks = peaks[allowed[peaks]]
    if not len(peaks):
        peaks = np.array([locations[np.argmax(spectrum[locations])]])
    peaks = peaks[np.argsort(spectrum[peaks])[::-1]]
    seeds = []
    separation = .75/duration
    for idx in peaks:
        freq = float(frequencies[idx])
        if all(abs(freq-old) > separation for old in seeds):
            seeds.append(freq)
        if len(seeds) >= 8:
            break

    # Avalia uma estimativa candidata para a identificação dos modos do FP.
    def estimate(freq):
        angle = 2*np.pi*freq*ts
        basis = np.column_stack((np.sin(angle), np.cos(angle), np.ones(len(ts))))
        coeff, *_ = np.linalg.lstsq(basis, ms, rcond=None)
        error = float(np.mean((basis@coeff-ms)**2))
        return error, coeff

    best = (float('inf'), None, None)
    # A largura de busca inclui o lobo principal da FFT de cada candidato.
    search_radius = 1.2/duration
    for seed in seeds:
        low = max(min_freq, seed-search_radius)
        high = min(max_freq, seed+search_radius)
        if high <= low:
            continue
        opt = minimize_scalar(lambda f: estimate(f)[0],
                              bounds=(low, high), method='bounded',
                              options={'xatol': 1e-5})
        err, coeff = estimate(float(opt.x))
        if err < best[0]:
            best = (err, float(opt.x), coeff)
    if best[1] is None:
        raise RuntimeError('Frequencia da modulacao nao identificada.')

    _, f, coeff = best
    a, b, off = coeff
    gain = float(np.hypot(a, b))
    phase = float(np.arctan2(b, a))
    if gain < 0.02:
        raise RuntimeError('Modulacao muito fraca para uma calibracao confiavel.')
    pred = mod_model(ti, gain, f, phase, float(off))
    denom = np.sum((m - m.mean())**2)
    r2 = 1-float(np.sum((m-pred)**2)/max(denom,1e-20))
    if r2 < .80:
        raise RuntimeError(
            f'Modulacao nao sinusoidal/irregular (R²={r2:.3f}); '            'nao e seguro usar esta frequencia na calibracao FP.')
    return FitSummary(dict(gain=gain, f=f, pzt=phase, off=float(off)), float(r2))


# Perfil local com fundo linear para localizar uma ressonância do FP.
def _lorentzian(t, t0, amp, gamma, baseline, slope):
    dt = t - t0
    return baseline + slope * dt + amp / (1.0 + (dt / gamma) ** 2)


def _local_fit(t, signal, i, width_samples, raw_prominence):
    """Ajuste Lorentziano local (centro, largura, amplitude e baseline)."""
    dt = float(np.median(np.diff(t)))
    half = max(9, int(np.ceil(2.3 * width_samples)))
    lo = max(0, int(i - half))
    hi = min(len(t), int(i + half + 1))
    if hi - lo < 12:
        return None
    tx = t[lo:hi]
    yy = signal[lo:hi]
    t0 = float(t[i])
    gam0 = max(1.4 * dt, float(width_samples) * dt / 2)
    b0 = float(np.median(np.r_[yy[:max(3, len(yy)//7)],
                                    yy[-max(3, len(yy)//7):]]))
    amp0 = max(float(signal[i] - b0), .4 * float(raw_prominence), .0005)
    scale_t = 1e-6  # reescalar variavel para us
    tau = (tx-t0)/scale_t
    g0 = gam0/scale_t
    span = max(float(max(abs(tau[0]), abs(tau[-1]))), 1.0)
    # slope em V/us; bounds suaves para o fundo local.
    # Função auxiliar de avaliação do modelo local.
    def fn(v):
        cen, amp, gam, bas, slope = v
        return bas + slope * (tau-cen) + amp/(1+((tau-cen)/gam)**2)
    init = [0, amp0, g0, b0, 0.0]
    low = [-max(2, .55*width_samples*dt/scale_t), 0, 0.7*dt/scale_t,
           float(np.min(yy))-.02, -0.008]
    high = [max(2, .55*width_samples*dt/scale_t),
            max(0.1, 4*amp0), max(3*g0, 2.0),
            float(np.max(yy))+.02, 0.008]
    try:
        out = least_squares(lambda v: fn(v) - yy, init,
                            bounds=(low, high), loss='soft_l1',
                            f_scale=max(.001, .05*amp0), max_nfev=100)
    except (ValueError, RuntimeError):
        return None
    cen, amp, gam, bas, slope = out.x
    if not out.success or not (amp>0 and gam>0):
        return None
    yfit = fn(out.x)
    r2 = 1 - np.sum((yy-yfit)**2)/max(np.sum((yy-yy.mean())**2), 1e-20)
    return dict(t=float(t0+cen*scale_t), amplitude=float(amp),
                gamma_us=float(gam), r2=float(r2), lo=lo, hi=hi,
                curve=yfit, baseline=float(bas), slope=float(slope))


def _scan_comb(x, derivative, prominence, expected_period,
               *, number_fsrs=None, modulation_gain=None):
    """Busca pente de ressonancias principal + atraso de modulacao em us.

    O escore circular soma proeminencias que caem em UMA unica fase modulo FSR.
    Modos transversais/menores somam incoerentemente e sao rejeitados.
    """
    # Restricao fisica pelo numero aproximado de intervalos FSR por rampa.
    # Um numero de FSR/rampa informado pelo usuario e um VINCULO, nao somente
    # uma sugestao vaga. Com N FSR, o periodo em tensao deve corresponder a
    # 2*gain/(N +- 0.5). Intervalos adjacentes N e N+1 nao se sobrepoem.
    if number_fsrs is not None:
        n = float(number_fsrs)
        if not n >= 2 or modulation_gain is None or modulation_gain <= 0:
            raise ValueError('FSRs por rampa ou amplitude de modulacao invalidos.')
        bounds = (2*modulation_gain/(n+0.5),
                  2*modulation_gain/(n-0.5))
        periods = np.linspace(*bounds, 241)
    else:
        bounds = (.7*expected_period, 1.3*expected_period)
        periods = np.linspace(*bounds, 241)
    delays = np.linspace(-25.0, 25.0, 101)
    weights = np.maximum(prominence - 0.006, 0.0) ** 1.5
    weights /= max(np.sum(weights), 1e-12)
    best = (-np.inf, None, None, None)
    for delay_us in delays:
        effective = x + delay_us*1e-6*derivative
        angles = (2j*np.pi)*(effective[None, :]/periods[:, None])
        total = np.exp(angles) @ weights
        k = int(np.argmax(abs(total)))
        score = float(abs(total[k]))
        if score > best[0]:
            best = (score, float(periods[k]), float(delay_us),
                    float(np.angle(total[k])/(2*np.pi)))
    return best


def _initial_main_comb(t, fp, mod, x_from='fit', max_pts=50000,
                   fsr_mhz=FSR_MHZ, n_peaks=None, min_prominence=None,
                   manual_peak_indices=None):
    """Extrai as ressonancias principais para INICIALIZAR o ajuste global.

    Parametros
    ----------
    t, fp, mod : arrays amostrados ao mesmo tempo (s, V, V).
    fsr_mhz    : FSR fisico conhecido, nao e um parametro livre.
    n_peaks    : numero de FSR em uma rampa completa (N intervalos, N+1 maximos ideais).
    manual_peak_indices : amostras dos picos da mesma familia selecionadas pelo usuario.
    min_prominence : proeminencia minima dos picos candidatos, em V (opcional).

    Resultados relevantes: res['mod'], ['mod_curve'], ['fp_curve'],
    ['peak_times'], ['peak_prominences'], ['peak_orders'], ['freq'],
    ['period_v'], ['delay_us'], ['rms_mhz'], ['quality'].
    """
    if x_from not in ('auto', 'fit'):
        raise ValueError("Para calibracao robusta use x_from='fit' (ou 'auto').")
    t, fp, mod = [np.asarray(a, dtype=float).ravel() for a in (t,fp,mod)]
    if len(t)<100 or len(t)!=len(fp) or len(t)!=len(mod):
        raise ValueError('t, FP e modulacao devem ter o mesmo tamanho (>100).')
    if not all(np.all(np.isfinite(a)) for a in (t,fp,mod)):
        raise ValueError('Ha NaN/inf na regiao selecionada.')
    if not np.all(np.diff(t)>0):
        raise ValueError('O eixo de tempo deve ser crescente.')
    if fsr_mhz <= 0:
        raise ValueError('FSR precisa ser positivo.')

    n_peaks = N_PEAKS_HINT if n_peaks is None else int(n_peaks)
    if n_peaks < 2:
        raise ValueError('n_peaks deve ser >=2.')
    t0 = float(t[0])
    tt = t-t0
    mod_out = fit_mod(tt, mod)
    mv = mod_out.best_values
    fitted_mod = mod_model(tt, **mv)
    der = mod_derivative(tt, **mv)
    expected_period = 2*mv['gain']/n_peaks
    if expected_period < 0.005:
        raise RuntimeError('Amplitude da modulacao muito pequena.')

    # Suavizacao apenas para detectar picos. O fit local usa o FP ORIGINAL.
    dt = float(np.median(np.diff(t)))
    sigma = max(1.0, min(4.0, (1.0e-6/dt)))
    smooth = gaussian_filter1d(fp, sigma)
    dynamic = float(np.percentile(smooth, 99.8) - np.percentile(smooth, 10))
    min_prominence = (max(.008, .15*dynamic) if min_prominence is None
                      else float(min_prominence))
    if min_prominence <= 0:
        raise ValueError('min_prominence precisa ser positivo.')
    candidates, props = find_peaks(smooth, prominence=min_prominence,
                                  distance=max(8, int(round(6.0e-6/dt))))
    if len(candidates)<3:
        raise RuntimeError('Poucos picos candidatos; selecione mais de uma rampa.')
    widths = peak_widths(smooth, candidates, rel_height=.5)[0]
    ok = (widths >= 3.5) & (widths <= max(45, 45e-6/dt))
    candidates = candidates[ok]
    widths = widths[ok]
    prominences = props['prominences'][ok]
    if len(candidates)<3:
        raise RuntimeError('Nao foram encontrados picos suficientemente estreitos.')

    is_manual = manual_peak_indices is not None
    if is_manual:
        manual = np.unique(np.asarray(manual_peak_indices, dtype=int).ravel())
        if len(manual) < 4:
            raise ValueError('Selecione no minimo quatro picos principais manualmente.')
        if np.any((manual < 0) | (manual >= len(fp))):
            raise ValueError('Ha picos manuais fora do intervalo da RUN.')
        # Os cliques sao aproximados: utilizar o maximo candidato mais proximo.
        tolerance = max(6, int(round(9e-6/dt)))
        matches = []
        for k in manual:
            nearest = int(np.argmin(abs(candidates-k)))
            if abs(int(candidates[nearest])-int(k)) > tolerance:
                raise ValueError('Um pico manual nao coincide com uma ressonancia '
                                 'detectada. Clique mais perto do maximo.')
            matches.append(nearest)
        selected = np.unique(matches)
        if len(selected) < 4:
            raise ValueError('Menos de quatro picos manuais distintos.')
        optimize_idx = selected
    else:
        # Para selecoes muito longas, a fase usa apenas picos proeminentes.
        sorted_strength = np.argsort(prominences)[::-1]
        optimize_idx = np.sort(sorted_strength[:min(350, len(sorted_strength))])

    # O numero N agora restringe realmente a busca do periodo em volts.
    scan = _scan_comb(fitted_mod[candidates[optimize_idx]],
                      der[candidates[optimize_idx]], prominences[optimize_idx],
                      expected_period, number_fsrs=n_peaks,
                      modulation_gain=mv['gain'])
    strength, period0, lag0_us, phase0 = scan
    corrected = fitted_mod[candidates] + lag0_us*1e-6*der[candidates]
    relative = (corrected/period0-phase0 + .5)%1-.5
    residual = relative*period0
    if not is_manual:
        prominent_cut = max(min_prominence, .65*np.percentile(prominences, 95))
        selected = np.flatnonzero((np.abs(residual) < .095*period0) &
                                  (prominences >= prominent_cut))
    if len(selected) < 4:
        raise RuntimeError('Menos de quatro picos principais consistentes. '
                           'Tente a selecao manual ou confira FSRs/rampa.')

    refined=[]
    for idx in selected:
        peak = _local_fit(t, fp, int(candidates[idx]), widths[idx], prominences[idx])
        if peak is not None and peak['r2'] >= (.50 if is_manual else .65):
            peak['prominence'] = float(prominences[idx])
            peak['index'] = int(candidates[idx])
            refined.append(peak)
    if len(refined)<4:
        raise RuntimeError('Nao foi possivel ajustar quatro picos principais.')

    peak_times = np.array([v['t'] for v in refined])
    prom = np.array([v['prominence'] for v in refined])
    tp = peak_times-t0
    px = mod_model(tp, **mv)
    pd = mod_derivative(tp, **mv)
    x_eff0 = px + lag0_us*1e-6*pd
    order = np.rint(x_eff0/period0-phase0).astype(int)
    # A mesma ordem nao pode estar duplicada na MESMA direcao da rampa:
    # isso costuma indicar que foi aceito um modo transversal/parasita.
    directions = np.sign(pd).astype(int)
    duplicates = {}
    for j, (k, direct) in enumerate(zip(order, directions)):
        key = (int(k), int(direct))
        if key in duplicates:
            if is_manual:
                raise ValueError('Ha dois picos manuais atribuidos ao mesmo FSR '
                                 'na mesma direcao de varredura. Revise a selecao.')
            previous = duplicates[key]
            if prom[j]*refined[j]['r2'] > prom[previous]*refined[previous]['r2']:
                duplicates[key] = j
        else:
            duplicates[key] = j
    if len(duplicates) != len(refined):
        keep = np.array(sorted(duplicates.values()), dtype=int)
        refined = [refined[j] for j in keep]
        peak_times, prom, tp, px, pd, x_eff0, order = (
            a[keep] for a in (peak_times, prom, tp, px, pd, x_eff0, order))
    if len(refined) < 4:
        raise RuntimeError('Ha menos de quatro picos principais distintos.')
    if len(np.unique(order))<3:
        raise RuntimeError('Os picos aceitos cobrem menos de tres ordens do FP.')
    order = order-order.min()  # indice relativo, nao modo longitudinal absoluto
    xmid=float(np.mean(px))
    use_quadratic=(len(refined)>=7 and len(np.unique(order))>=4)

    # Minimos quadrados robustos aplicados apenas aos CENTROS selecionados.
    # x(t) + lag*x'(t) + q*(x(t)-xmid)^2 = b + period*ordem
    # Avalia os resíduos da calibração para o conjunto de parâmetros atual.
    def residual_params(v):
        lag, q, period, baseline=v
        return (px + lag*1e-6*pd + q*(px-xmid)**2 -
                (baseline + period*order))*np.sqrt(prom/np.median(prom))

    b0=float(np.median(x_eff0 - period0*order))
    min_period = 2*mv['gain']/(n_peaks+.5)
    max_period = 2*mv['gain']/(n_peaks-.5)
    lo=[-35.0, -.18 if use_quadratic else -.000000001,
        min_period, b0-2]
    hi=[ 35.0,  .18 if use_quadratic else  .000000001,
        max_period, b0+2]
    try:
        opt = least_squares(residual_params,
                            [lag0_us, 0.0, np.clip(period0, min_period+1e-8,
                                                 max_period-1e-8), b0],
                            bounds=(lo,hi), loss='soft_l1', f_scale=.014,
                            max_nfev=500)
    except Exception as e:
        raise RuntimeError(f'Falha na calibracao principal: {e}') from e
    lag_us, q, period, base=map(float,opt.x)
    xeff_peaks=px + lag_us*1e-6*pd + q*(px-xmid)**2
    res_v=xeff_peaks-(base+period*order)
    rms_v=float(np.sqrt(np.mean(res_v**2)))
    rms_mhz=float(rms_v*fsr_mhz/period)
    if not opt.success or not (rms_mhz < .11*fsr_mhz):
        raise RuntimeError(f'Calibracao reprovada: RMS={rms_mhz:.0f} MHz '
                           '(verifique picos e regiao).')

    # Eixo MHz relativo, construido com um FSR de 880 MHz por modo principal.
    x_effective=fitted_mod + lag_us*1e-6*der + q*(fitted_mod-xmid)**2
    f_absolute=fsr_mhz*(x_effective-base)/period
    f_center=fsr_mhz*(np.median(order))
    freq=f_absolute-f_center
    # Nao extrapolar a calibracao para fora da cobertura dos picos principais.
    bound_lo, bound_hi=(min(xeff_peaks), max(xeff_peaks))
    safe=(x_effective >= bound_lo - .35*period) & (x_effective <= bound_hi+.35*period)
    # Curva da senoide tem velocidade quase nula na reversao: a informacao em
    # frequencia ai se torna altamente sensivel a ruído e incerteza temporal.
    safe &= (np.abs(der) > .10*np.max(np.abs(der)))
    # NaN interrompe as linhas do grafico; as APDs originais ficam intactas.
    freq=np.where(safe, freq, np.nan)

    # Ajuste do FP SOMENTE perto das ressonancias da familia principal.
    fp_curve=np.full_like(fp, np.nan)
    for peak in refined:
        lo,hi=peak['lo'],peak['hi']
        # Recortar a cauda para nao desenhar uma baseline artificial longa.
        radius=max(5,int(np.ceil(2.4*peak['gamma_us']*1e-6/dt)))
        cen=int(peak['index'])
        a=max(lo,cen-radius)
        b=min(hi,cen+radius+1)
        if b<=a:continue
        fp_curve[a:b]=np.interp(t[a:b], t[lo:hi], peak['curve'])

    info=dict(mod=mod_out, mod_curve=fitted_mod, fp_curve=fp_curve,
              freq=freq, factor=float(fsr_mhz/period), fator=float(fsr_mhz/period),
              period_v=period, delay_us=lag_us, quadratic_q=q,
              rms_mhz=rms_mhz, strength=strength,
              peak_times=peak_times, peak_indices=np.array([v['index'] for v in refined]),
              peak_prominences=prom, peak_orders=order,
              peak_r2=np.array([v['r2'] for v in refined]),
              peak_centers_voltage=xeff_peaks, peak_residual_mhz=res_v*fsr_mhz/period,
              candidates_indices=candidates, x_full=x_effective,
              x_from='fit', sweep_mhz=float(fsr_mhz*np.ptp(x_effective)/period),
              quality=('bom' if rms_mhz<.05*fsr_mhz else 'verificar'),
              n_main=len(refined), n_fsrs_ramp=float(2*mv['gain']/period),
              n_fsrs_requested=n_peaks, selection_mode='manual' if is_manual else 'automatico',
              fsr_mhz=fsr_mhz,
              t0=t0)
    return info


def time_to_freq(result, fsr_mhz=FSR_MHZ):
    """Devolve frequencia relativa (MHz) e fator local MHz/V do resultado."""
    if not np.isclose(fsr_mhz, result['fsr_mhz']):
        raise ValueError('Use o mesmo FSR com que o ajuste foi construido.')
    return result['freq'], result['factor']


# -----------------------------------------------------------------------------
# Ajuste global da transmissao Airy, apenas na familia de modos selecionada
# -----------------------------------------------------------------------------
def airy_global(x, dxdt, A, r, fsr, phi, off, slope, c2, delay_us):
    """Transmissao de Airy normalizada (pico unitario) sobre o eixo x.

    x: modulacao AJUSTADA e centrada na media da regiao (V).
    dxdt: derivada da mesma modulacao (V/s).
    fsr: periodo de 2 pi em VOLTS; nao confundir com FSR_MHZ conhecido.
    phi: fase optica radiana na origem x=0 (convencao: maximo quando phi=0).
    delay_us: atraso efetivo de primeira ordem (microsegundos).
    c2: coeficiente de distorcao quadratica em V^-1.
    """
    effective = x + delay_us*1e-6*dxdt + c2*x*x
    phase = (2*np.pi/fsr)*effective + phi
    # Forma numericamente estavel perto da ressonancia.
    den = (1-r)**2 + 4*r*np.sin(phase/2)**2
    return off + slope*x + A * ((1-r)**2 / den)


# Reduz a fase ao intervalo periódico empregado pelo ajuste.
def _wrap_phase(phi):
    return float((phi + np.pi) % (2*np.pi) - np.pi)


def fit_fp_and_mod(t, fp, mod, x_from='fit', max_pts=50000,
                   fsr_mhz=FSR_MHZ, n_peaks=None, min_prominence=None,
                   manual_peak_indices=None):
    """Ajusta uma unica Airy GLOBAL ancorada nas ressonancias principais.

    A selecao por proeminencia serve para inicializacao e mascaramento, nao
    substitui o ajuste global. Picos secundarios ficam fora da funcao de custo.

    Saida:
      ['fp'].best_values: A, r, fsr, phi, off, slope, c2, delay_us, dphi.
      ['mod'].best_values: gain, f, pzt, off.
      ['fp_curve']: Airy global ao longo de TODO o sinal (inclui trechos
                    nos quais modos secundarios aparecem nos dados).
      ['freq']: eixo relativo (MHz), nao extrapolado alem da familia confiavel.
    IMPORTANTE: dphi=0 fica fixo neste modelo (nao e um parametro medido).
    R2_main e calculado apenas nas janelas proximas aos picos principais.
    """
    # Primeira etapa e a identificacao automatica da familia PRINCIPAL.
    init = _initial_main_comb(t, fp, mod, x_from=x_from, max_pts=max_pts,
                              fsr_mhz=fsr_mhz, n_peaks=n_peaks,
                              min_prominence=min_prominence,
                              manual_peak_indices=manual_peak_indices)
    t = np.asarray(t, float)
    fp = np.asarray(fp, float)
    tt = t-t[0]
    pm=init['mod'].best_values
    mfit = init['mod_curve']
    x = mfit - np.mean(mfit)
    dxdt = mod_derivative(tt, **pm)
    peak_i = init['peak_indices'].astype(int)
    peak_i = peak_i[(peak_i >= 1) & (peak_i < len(fp)-1)]
    if len(peak_i) < 4:
        raise RuntimeError('Quatro ressonancias principais sao necessarias para ajustar a Airy global.')

    smoothed = gaussian_filter1d(fp, max(1.0, min(4.0, 1e-6 / np.median(np.diff(t)))))
    widths = peak_widths(smoothed, peak_i, rel_height=0.5)[0]
    widths=np.clip(widths, 3., max(6., 0.04*len(fp)))
    # Janelas em torno de TODOS os picos principais. Os demais picos NAO
    # contribuem para a otimizacao, ainda que aparecam na curva observada.
    indices=np.arange(len(fp))[:,None]
    nearest = np.min(np.abs(indices - peak_i[None,:]) / widths[None,:], axis=1)
    window = nearest <= 2.7
    # Elimina do ajuste um pico secundario dentro de uma janela principal
    # somente se estiver suficientemente distante do maximo principal.
    sec_i=np.setdiff1d(init['candidates_indices'], peak_i)
    if len(sec_i):
        nearest_sec = np.min(abs(np.arange(len(fp))[:,None]-sec_i[None,:]),axis=1)
        nearest_main = np.min(abs(np.arange(len(fp))[:,None]-peak_i[None,:]),axis=1)
        window &= ~((nearest_sec < 5) & (nearest_main>4))
    if window.sum() < 80:
        raise RuntimeError('Poucos pontos nas janelas das ressonancias principais.')

    # Parametrizacao do angulo pela POSICAO da fase em volts (base). A fase
    # phi e derivada no fim e permite testar varias origens sem modulo 2*pi.
    per0=float(init['period_v'])
    lag0=float(init['delay_us'])
    q0=float(init['quadratic_q'])
    effective_centers = (x[peak_i] + lag0*1e-6*dxdt[peak_i]
                         + q0*x[peak_i]**2)
    orders=init['peak_orders'].astype(int)
    base0=float(np.median(effective_centers - per0*orders))
    off0=float(np.percentile(fp[window], 15))
    A0=float(np.percentile(fp[peak_i],50)-off0)
    A0=max(.006,A0)
    amp_limit=max(.10,3*A0)
    # r0 inicialmente ~0.9, refinado junto com todos os outros parametros.
    p0=np.array([A0,.90,per0,base0,lag0,q0,off0,0.0])
    lower=np.array([.0001,.55,.92*per0,base0-.12*per0,
                    max(-40,lag0-15),-.20,-.025,-.04])
    upper=np.array([amp_limit,.997,1.08*per0,base0+.12*per0,
                    min(40,lag0+15),.20,.035,.04])
    # O ajuste global tambem RESPEITA N FSRs/rampa (nao apenas a inicializacao).
    n_fsr = float(init['n_fsrs_requested'])
    gain_mod = float(pm['gain'])
    lower[2] = max(lower[2], 2*gain_mod/(n_fsr+0.5))
    upper[2] = min(upper[2], 2*gain_mod/(n_fsr-0.5))
    if upper[2] <= lower[2]:
        raise RuntimeError('As restricoes do numero de FSRs sao incompatíveis.')
    p0=np.clip(p0,lower+1e-9,upper-1e-9)

    # Calcula a curva prevista para o conjunto de parâmetros atual.
    def render(v, xx=x, d=dxdt):
        A,r,period,base,lag,q,off,slope=v
        # Pico na ordem inteira, sen(0)=0. Equivalente a phi=-2*pi*base/period.
        z=xx+lag*1e-6*d+q*xx*xx
        angle=2*np.pi*(z-base)/period
        transmission=(1-r)**2/((1-r)**2+4*r*np.sin(angle/2)**2)
        return off+slope*xx+A*transmission

    # O robust loss reduz a influencia de contaminacoes remanescentes;
    # NENHUM pico secundario vira um parametro extra da Airy.
    scale=max(0.002,0.12*A0)
    # Reforca a coerencia da familia de modos: o ajuste global de intensidade
    # nao pode deslocar as ressonancias para um modo secundario vizinho.
    # A penalidade e expressa em volts (mesma unidade da curva do FP).
    center_weight = (2.5*scale*np.sqrt(window.sum()/len(peak_i)))
    # Função objetivo usada para comparar os parâmetros candidatos.
    def objective(v):
        A,r,period,base,lag,q,off,slope = v
        signal_error = render(v, x[window], dxdt[window])-fp[window]
        center_voltage = x[peak_i]+lag*1e-6*dxdt[peak_i]+q*x[peak_i]**2
        mode_error = (center_voltage-base-period*orders)/period
        return np.r_[signal_error, center_weight*mode_error/.025]

    fit=least_squares(objective,
                      p0,bounds=(lower,upper),loss='soft_l1',f_scale=scale,
                      max_nfev=500, xtol=1e-10, ftol=1e-10, gtol=1e-10)
    if not fit.success:
        raise RuntimeError('A Airy global nao convergiu: ' + str(fit.message))
    A,r,period,base,lag,q,off,slope=[float(v) for v in fit.x]
    phi=_wrap_phase(-2*np.pi*base/period)
    model_curve=render(fit.x)
    residual=fp[window]-model_curve[window]
    var=np.sum((fp[window]-np.mean(fp[window]))**2)
    r2main=float(1-np.sum(residual**2)/max(var,1e-20))
    # Consistencia dos centros com o novo modelo (nao e uma incerteza absoluta).
    xe_peaks=x[peak_i]+lag*1e-6*dxdt[peak_i]+q*x[peak_i]**2
    residual_centers=(xe_peaks-base-period*orders)*fsr_mhz/period
    rms=float(np.sqrt(np.mean(residual_centers**2)))

    # A escala final de frequencia usa a fase da MESMA Airy global ajustada.
    x_effective=x+lag*1e-6*dxdt+q*x*x
    mhz_absolute=(x_effective-base)*fsr_mhz/period
    lo,hi=float(min(xe_peaks)),float(max(xe_peaks))
    good=((x_effective >= lo-.35*period) & (x_effective <= hi+.35*period)
          & (abs(dxdt)>.10*np.max(abs(dxdt))))
    freq=np.where(good,mhz_absolute-np.median(orders)*fsr_mhz,np.nan)

    finesse=float(np.pi*np.sqrt(r)/(1-r))
    fp_params=dict(A=A,r=r,fsr=period,phi=phi,off=off,slope=slope,
                   c2=q,delay_us=lag,dphi=0.0)
    n_fsrs_final = float(2*gain_mod/period)
    quality_ok = rms < .05*fsr_mhz and r2main >= .80
    warnings = []
    if not quality_ok:
        warnings.append('verificar Airy global')
    if abs(n_fsrs_final - n_fsr) > .47:
        warnings.append('FSRs/rampa no limite: confira a contagem')
    init.update(fp=FitSummary(fp_params,r2main,success=True),
                fp_curve=model_curve, period_v=period,
                factor=float(fsr_mhz/period), fator=float(fsr_mhz/period),
                phi=phi, delay_us=lag, quadratic_q=q,
                x_full=x_effective, freq=freq, rms_mhz=rms,
                n_fsrs_ramp=n_fsrs_final,
                finesse=finesse, fit_window=window,
                r2_main=r2main, peak_residual_mhz=residual_centers,
                sweep_mhz=float(fsr_mhz*np.ptp(x_effective)/period),
                quality=('bom (centros + Airy)' if quality_ok else '; '.join(warnings)))
    return init


# YB_FP_MEDIA_RUN_INTEIRA_V1 — ajuste de medias de rampas em toda a aquisicao
# Whole-acquisition FP fit using separately averaged rising/falling sweeps.


def _average_branches(t, fp, mod_curve, derivative, gain, n_bins=700):
    """Fold full half-cycles onto a common fitted-PZT-voltage grid."""
    xaxis = np.linspace(-.98 * gain, .98 * gain, n_bins)
    sign = np.where(derivative >= 0, 1, -1)
    edges = np.r_[0, np.flatnonzero(np.diff(sign) != 0)+1, len(t)]
    traces={1:[], -1:[]}
    ref_center = 0.5*(float(np.max(mod_curve))+float(np.min(mod_curve)))
    for lo,hi in zip(edges[:-1],edges[1:]):
        if hi-lo < 45:
            continue
        xx = mod_curve[lo:hi]-ref_center
        yy = fp[lo:hi]
        if xx.max()-xx.min() < 1.83*gain:
            continue
        if sign[lo]<0:
            xx=xx[::-1]
            yy=yy[::-1]
        if xx[0] > xaxis[0] or xx[-1] < xaxis[-1]:
            continue
        traces[int(sign[lo])].append(np.interp(xaxis, xx, yy))
    if min(len(traces[1]),len(traces[-1])) < 2:
        raise RuntimeError('A media do FP exige pelo menos duas subidas e duas descidas completas da modulacao.')
    # Calcula uma média robusta dos valores agrupados.
    def trimmed_mean(series):
        matrix = np.sort(np.asarray(series), axis=0)
        n = len(matrix)
        trim = int(np.floor(.10*n))
        return matrix[trim:n-trim].mean(axis=0)
    return xaxis, trimmed_mean(traces[1]), trimmed_mean(traces[-1]), len(traces[1]),len(traces[-1])


def _fit_branch(x, y, gain):
    """Fit the Airy function near the dominant peak family, anchoring the mode order.

    An independent x->mode phase mapping allows scan nonlinearities and
    direction hysteresis; both branches are fitted to the average trace.
    """
    dx = float(np.median(np.diff(x)))
    sm = gaussian_filter1d(y, 1.3)
    dynamic=float(np.percentile(sm,99)-np.percentile(sm,10))
    if dynamic < .002:
        raise RuntimeError('Picos principais pouco contrastados no FP medio.')
    rawp, prop=find_peaks(sm, prominence=max(.10*dynamic,.001), distance=7)
    if len(rawp) < 2:
        raise RuntimeError('A media contem menos de dois picos para calibrar o FSR.')
    prom = prop['prominences']
    # A cavidade apresenta frequentemente duas familias de picos (fundamental e
    # transversos). O limiar somente em proeminencia confundia a familia fraca
    # com a principal, principalmente perto das bordas do scan.
    # A altura sobre o fundo LOCAL separa essas familias antes do ajuste.
    background = percentile_filter(sm, percentile=10, size=41, mode='nearest')
    height = np.maximum(0., sm[rawp] - background[rawp])
    max_height = float(np.max(height))
    keep = ((height >= .62*max_height) &
            (prom >= max(.18*float(np.max(prom)), .095*dynamic)))
    p = rawp[keep]
    if len(p) < 3:
        # Se o sinal for fraco, aceitar menos contraste, mas exigir consistencia
        # espacial e no minimo duas ressonancias independentes.
        keep = ((height >= .53*max_height) &
                (prom >= max(.24*float(np.max(prom)), .13*dynamic)))
        p = rawp[keep]
    if len(p) < 2:
        raise RuntimeError('Nao ha dois picos principais identificaveis na media FP.')
    xp=x[p]
    widths=peak_widths(sm,p,rel_height=.5)[0]*dx
    # Reject satellites very near another selected main peak, then sort.
    medspacing=float(np.median(np.diff(xp)))
    if medspacing < .06*gain:
        raise RuntimeError('Picos muito proximos para estimar o FSR; verifique modos transversais.')
    k=np.r_[0,np.cumsum(np.maximum(1,np.rint(np.diff(xp)/medspacing).astype(int)))]
    deg=2 if len(p)>=3 else 1
    zz=x/gain
    zpk=xp/gain
    poly=np.polyfit(zpk,k,deg)
    if deg==2:
        q0,c10,c00=map(float,poly)
    else:
        c10,c00=map(float,poly)
        q0=0.0
    if c10<=0:
        raise RuntimeError('Sentido de calibracao invertido; possivel atribuicao errada de modos.')
    # One curve per scan direction, common Airy form but independent x->phase.
    amp0=max(float(np.percentile(y,99.5)-np.percentile(y,8)),1e-4)
    off0=float(np.percentile(y,8))
    widths=np.clip(widths, .01*gain, .20*gain)
    in_peak=np.zeros(len(x),bool)
    for xc,w in zip(xp,widths):
        in_peak |= np.abs(x-xc)<min(.22*medspacing,max(.065*medspacing,2.8*w))
    in_back=~in_peak
    if np.count_nonzero(in_peak)<25:
        raise RuntimeError('Poucos pontos nos picos principais da media FP.')

    # Converte os parâmetros do ajuste em coeficientes da calibração.
    def params_to_poly(v):
        # q fixed for branches with fewer than 4 main peaks
        if deg==1:
            A,r,c0,c1,off,slope=v
            return A,r,c0,c1,0.,off,slope
        return tuple(v)

    # Calcula a fase óptica prevista pelo modelo de calibração.
    def phase_model(v, z=zz):
        A,r,c0,c1,q,off,slope=params_to_poly(v)
        ph=c0+c1*z+q*z*z
        airy=((1-r)**2)/((1-r)**2+4*r*np.sin(np.pi*ph)**2)
        return off+slope*z+A*airy

    # Avalia a função de custo para o ajuste da calibração.
    def cost(v):
        A,r,c0,c1,q,off,slope=params_to_poly(v)
        pred=phase_model(v)
        # The weaker satellite modes cannot dominate the model fit.
        # Keep low weight on off-peak areas to constrain background.
        center_offset=c0+c1*zpk+q*zpk*zpk-k
        return np.r_[(pred[in_peak]-y[in_peak]),
                     .16*(pred[in_back]-y[in_back]),
                     3.5*amp0*center_offset]
    low=[.08*amp0,.22,c00-.50,c10*.76]
    high=[3.0*amp0,.997,c00+.50,c10*1.24]
    p0=[amp0,.83,c00,c10]
    if deg==2:
        # allow relevant nonlinear response, prevent dphase/dx sign reversal
        qlim=min(max(abs(q0)*2+.02,.08),.55*c10)
        low += [max(-qlim,q0-qlim)]
        high += [min(qlim,q0+qlim)]
        p0 += [float(np.clip(q0,low[-1]+1e-6,high[-1]-1e-6))]
    low += [off0-.25*amp0,-.6*amp0]
    high += [off0+.55*amp0,.6*amp0]
    p0 += [off0,0.]
    fit=least_squares(cost,np.clip(p0,np.array(low)+1e-9,np.array(high)-1e-9),
         bounds=(low,high),loss='soft_l1',f_scale=max(.001, .08*amp0),
         max_nfev=420,xtol=1e-9,ftol=1e-9,gtol=1e-9)
    if not fit.success:
        raise RuntimeError('A funcao de Airy nao convergiu na media.')
    A,r,c0,c1,q,off,slope=params_to_poly(fit.x)
    pred=phase_model(fit.x)
    var=np.sum((y[in_peak]-np.mean(y[in_peak]))**2)
    r2=1-np.sum((pred[in_peak]-y[in_peak])**2)/max(var,1e-20)
    # center residual for explicit model validation (not a systematic error)
    resid=(c0+c1*zpk+q*zpk*zpk-k)
    if c1-2*abs(q)*.95<=0:
        raise RuntimeError('O mapeamento FP nao e monotono nesta rampa.')
    if r2<.60:
        raise RuntimeError(f'O ajuste Airy medio nao foi confiavel (R²={r2:.2f}).')
    return dict(phase_coeff=(c0,c1,q),amplitude=A,r=r,off=off,slope=slope,
                r2=float(r2),rmse=float(np.sqrt(np.mean((pred[in_peak]-y[in_peak])**2))),
                n_modes=int(len(p)),peak_positions=xp, peak_orders=k,
                peak_phase_residual=resid, mean_fit=pred,peak_mask=in_peak,
                prominence=np.asarray(prop['prominences'][keep]),mode_indices=p)


def fit_fp_average_all(t,fp,mod,fsr_mhz=FSR_MHZ,n_peaks=None):
    """Calibracao usando a RUN inteira e medias aparadas em cada sentido."""
    t,fp,mod=[np.asarray(a,float).ravel() for a in (t,fp,mod)]
    if len(t)<1000 or len(t)!=len(fp) or len(t)!=len(mod):
        raise ValueError('A aquisicao deve ter mais de 1000 amostras sincronizadas.')
    if not all(np.isfinite(a).all() for a in (t,fp,mod)):
        raise ValueError('A aquisicao contem NaN ou infinito.')
    tt=t-t[0]
    result_mod=fit_mod(tt,mod)
    pm=result_mod.best_values
    xfit=mod_model(tt,**pm)
    der=mod_derivative(tt,**pm)
    gain=float(pm['gain'])
    if gain<.01:
        raise RuntimeError('A modulacao nao tem amplitude suficiente.')
    axis,up,dn,n_up,n_dn=_average_branches(t,fp,xfit,der,gain)
    results={1:_fit_branch(axis,up,gain),-1:_fit_branch(axis,dn,gain)}
    # Alinhar os numeros de ordem ENTRE os sentidos pela continuidade fisica
    # nos pontos de inversao. O metodo antigo usava o pico mais proximo no
    # centro da varredura e podia introduzir um salto artificial de 1 FSR
    # quando a subida e a descida diferiam cerca de meio FSR.
    c0u,c1u,qu=results[1]['phase_coeff']
    c0d,c1d,qd=results[-1]['phase_coeff']
    turning=np.array([-.98,.98])
    modes_up=c0u+c1u*turning+qu*turning**2
    modes_down=c0d+c1d*turning+qd*turning**2
    integer_shifts=np.arange(-8,9)
    errors=np.mean((modes_up[None,:]-modes_down[None,:]
                     -integer_shifts[:,None])**2,axis=1)
    kd_offset=int(integer_shifts[int(np.argmin(errors))])
    results[-1]['phase_coeff']=(c0d+kd_offset,c1d,qd)
    results[-1]['peak_orders']=results[-1]['peak_orders']+kd_offset
    edge_disagreement=float(np.sqrt(np.min(errors)))
    center_disagreement=float(abs(c0u-(c0d+kd_offset)))
    # Compare slopes; if inconsistent, a valid shared frequency scale is uncertain
    c1u=results[1]['phase_coeff'][1];c1d=results[-1]['phase_coeff'][1]
    asym=abs(c1u-c1d)/max((c1u+c1d)*.5,1e-9)
    # Evaluate entire RUN directly; APD zoom is strictly independent.
    xf=xfit-float(pm['off'])
    direction=np.where(der>=0,1,-1)
    phase=np.empty_like(xf)
    pred=np.empty_like(xf)
    for sign in (1,-1):
        mask=direction==sign
        z=xf[mask]/gain
        r=results[sign]
        c0,c1,q=r['phase_coeff']
        phase[mask]=c0+c1*z+q*z*z
        den=(1-r['r'])**2+4*r['r']*np.sin(np.pi*phase[mask])**2
        pred[mask]=r['off']+r['slope']*z+r['amplitude']*(1-r['r'])**2/den
    covered=np.r_[results[1]['peak_orders'],results[-1]['peak_orders']]
    ref_mode=float(np.median(covered))
    # Extrapolation is not valid beyond measured principal resonances.
    good=np.zeros_like(xf,dtype=bool)
    for sign in (1,-1):
        sel=direction==sign
        lo=float(min(results[sign]['peak_orders'])-.38)
        hi=float(max(results[sign]['peak_orders'])+.38)
        good[sel]=(phase[sel]>=lo) & (phase[sel]<=hi)
    good &= abs(der)>.10*np.max(abs(der))
    f=np.where(good,(phase-ref_mode)*fsr_mhz,np.nan)
    # A mesma janela de validade deve ser aplicada ao DESENHO da Airy.
    # Fora dos modos identificados, ou perto das inversões do PZT, continuar
    # a curva cria ressonâncias fictícias e liga trechos de rampas distintas.
    # NaNs interrompem corretamente a linha vermelha no PyQtGraph.
    pred[~good] = np.nan
    # Use observed raw peaks only for GUI annotations and a separate center diagnostic.
    peak_data=gaussian_filter1d(fp,max(1.,min(4.,1e-6/np.median(np.diff(t)))))
    rawp,prop=find_peaks(peak_data,prominence=max(.004,.12*max(results[1]['amplitude'],results[-1]['amplitude'])),
          distance=max(8,int(round(6e-6/np.median(np.diff(t))))))
    dev=phase[rawp]-np.rint(phase[rawp])
    near=np.abs(dev)<.085
    inds=rawp[near]
    if len(inds)>360:
        inds=inds[np.linspace(0,len(inds)-1,360,dtype=int)]
    pk_order=np.rint(phase[inds]).astype(int)
    residual_mhz=(phase[inds]-pk_order)*fsr_mhz
    rms=float(np.sqrt(np.mean(residual_mhz**2))) if len(inds) else float('inf')
    r_eff=float(np.mean([results[i]['r'] for i in (1,-1)]))
    finesse=float(np.pi*np.sqrt(r_eff)/(1-r_eff))
    r2mean=float(.5*(results[1]['r2']+results[-1]['r2']))
    period_v=float(gain/(.5*(c1u+c1d))) # when z=x/g, phase slope c1/g => period=g/c1
    max_nfsr=float(c1u+c1d)
    # Quality alerts: phase alignment across branches can be ambiguous by integer mode
    msgs=[]
    if r2mean<.83: msgs.append('R² medio baixo')
    if asym>.12: msgs.append('subida/descida com escalas diferentes')
    if min(results[1]['n_modes'],results[-1]['n_modes'])<3:
        msgs.append('apenas dois modos por sentido; escala preliminar')
    elif min(results[1]['n_modes'],results[-1]['n_modes'])==3:
        msgs.append('curvatura estimada de apenas tres modos; valide a escala')
    estimated_period=2*gain/max(max_nfsr,1e-8)
    if edge_disagreement>.25:
        msgs.append(f'inversoes subida/descida discordam {edge_disagreement:.2f} FSR; valide a fase')
    if center_disagreement>.30:
        msgs.append(f'ramas diferem {center_disagreement:.2f} FSR no centro (atraso/histerese); valide')
    quality='bom (medias separadas)' if not msgs else 'VERIFICAR: '+'; '.join(msgs)
    model_r=dict(A=float(.5*(results[1]['amplitude']+results[-1]['amplitude'])),
                 r=r_eff,fsr=period_v,phi=float(0),off=float(.5*(results[1]['off']+results[-1]['off'])),
                 slope=float(.5*(results[1]['slope']+results[-1]['slope'])),c2=0.,
                 delay_us=0.,dphi=float(results[-1]['phase_coeff'][0]-results[1]['phase_coeff'][0]))
    return dict(mod=result_mod,mod_curve=xfit,fp=FitSummary(model_r,r2mean,True),
       fp_curve=pred,freq=f,period_v=period_v, factor=float(fsr_mhz/period_v),
       fator=float(fsr_mhz/period_v),delay_us=0.,quadratic_q=0.,
       rms_mhz=rms, r2_main=r2mean, finesse=finesse, quality=quality,
       peak_times=t[inds],peak_indices=inds, peak_orders=pk_order,
       peak_residual_mhz=residual_mhz,peak_prominences=np.full(len(inds),np.nan),
       peak_centers_voltage=xf[inds],peak_r2=np.full(len(inds),np.nan),
       n_main=len(inds),n_fsrs_ramp=max_nfsr,
       n_fsrs_requested=n_peaks if n_peaks is not None else 0,
       selection_mode=f'FP medio ({n_up} subidas + {n_dn} descidas)',
       fsr_mhz=float(fsr_mhz),t0=float(t[0]),x_from='fit',x_full=xf,
       fit_window=good, sweep_mhz=float(fsr_mhz*max_nfsr),
       avg_x=axis,avg_up=up,avg_down=dn,
       avg_fit_up=results[1]['mean_fit'],avg_fit_down=results[-1]['mean_fit'],
       avg_n_up=n_up,avg_n_down=n_dn,avg_up_r2=results[1]['r2'],avg_down_r2=results[-1]['r2'],
       avg_up_modes=results[1]['n_modes'], avg_down_modes=results[-1]['n_modes'],
       avg_mode_alignment_offset=kd_offset,
       avg_turning_disagreement_fsr=edge_disagreement,
       avg_center_disagreement_fsr=center_disagreement,
       mod_frequency_hz=float(pm['f']), mod_fit_r2=float(result_mod.r2))


# ============================================================================
# Correção da modulação de intensidade nos APDs
# ============================================================================

# Normalização independente de cada APD pelo último período medido.

def estimate_mod_frequency(mod, rate, nominal=1500.0):
    """Estima a frequência por cruzamentos ascendentes, sem ajustar senoide.

    nominal é apenas uma escala para a janela de suavização e a rejeição
    de cruzamentos espúrios. O sinal de APD não é suavizado.
    """
    mod = np.asarray(mod, dtype=float)
    if mod.ndim != 1 or not np.all(np.isfinite(mod)) or rate <= 0 or nominal <= 0:
        raise ValueError('Sinal de modulação ou taxa inválida.')
    window = max(5, int(rate / nominal / 25) | 1)
    if len(mod) < max(window, 5):
        raise ValueError('Registro muito curto para estimar frequência.')
    smooth = savgol_filter(mod, window, 2)
    low, high = np.percentile(smooth, [5, 95])
    if high - low <= 1e-9:
        raise ValueError('Canal Modulation sem excursão suficiente.')
    center = (low + high) / 2
    i = np.flatnonzero((smooth[:-1] < center) & (smooth[1:] >= center))
    crosses = i + (center - smooth[i]) / (smooth[i+1] - smooth[i])
    # Rejeita cruzamentos próximos por ruído; aceita variações da frequência.
    if len(crosses) < 3:
        raise ValueError('Menos de três cruzamentos ascendentes.')
    keep = [crosses[0]]
    for c in crosses[1:]:
        if c - keep[-1] > 0.3 * rate / nominal:
            keep.append(c)
    d = np.diff(keep)
    if len(d) < 2:
        raise ValueError('Não foi possível identificar ciclos suficientes.')
    p = np.median(d)
    good = np.abs(d - p) < 0.05 * p
    if np.count_nonzero(good) < 2 or np.mean(good) < 0.8:
        raise ValueError('Periodicidade irregular; informe a frequência manualmente.')
    # Média das distâncias válidas reduz erro aleatório de fase.
    period = float(np.mean(d[good]))
    return dict(frequency=rate / period, period_samples=period,
                jitter_samples=float(np.std(d[good])), cycles=int(np.sum(good)))


NORMALIZATION_METHODS = {
    'integer': 'Inteiro (período arredondado)',
    'compensated': 'Inteiro compensado (blocos alternados)',
    'linear': 'Interpolação linear (período fracionário)',
}


def estimate_apd_frequency(signal, rate, nominal=1500.0):
    """Estimativa independente por autocorrelação da cauda (até 8 ciclos).

    A busca é local (±20% no período). O filtro e a remoção da tendência
    são exclusivos da estimativa; a referência usa o APD bruto.
    """
    y = np.asarray(signal, dtype=float)
    if (y.ndim != 1 or not np.all(np.isfinite(y)) or
            not np.isfinite(rate) or not np.isfinite(nominal) or rate <= 0 or nominal <= 0):
        raise ValueError('APD, taxa ou frequência nominal inválidos.')
    p = rate / nominal
    if p < 10 or len(y) < 4*p:
        raise ValueError('São necessários pelo menos quatro ciclos para estimar pelo APD.')
    tail = y[-min(len(y), int(np.ceil(8*p))):]
    window = max(5, int(p/50) | 1)
    z = detrend(savgol_filter(tail, window, 2))
    if np.linalg.norm(z) <= 1e-10:
        raise ValueError('APD sem modulação detectável.')
    n = len(z)
    corr = correlate(z, z, mode='full', method='fft')[n-1:]
    lag = np.arange(n)
    cs = np.r_[0., np.cumsum(z*z)]
    norm = np.sqrt(np.maximum(cs[n-lag]*(cs[-1]-cs[lag]), 1e-30))
    corr = corr / norm
    lo, hi = max(2, int(np.ceil(.8*p))), min(n-2, int(np.floor(1.2*p)))
    if hi <= lo+2:
        raise ValueError('Faixa de busca insuficiente.')
    k = lo + int(np.argmax(corr[lo:hi+1]))
    if k in (lo, hi) or corr[k] < .5:
        raise ValueError('Periodicidade do APD pouco confiável; informe a frequência manualmente.')
    l, m, r = corr[k-1:k+2]
    denom = l-2*m+r
    delta = float(np.clip(.5*(l-r)/denom, -.5, .5)) if denom < 0 else 0.
    period = k+delta
    return dict(frequency=rate/period, period_samples=period, correlation=float(m))


def normalize_last_period(signal, rate, frequency, end_index=None, dark=0.0,
                          method='linear'):
    """Divide pelo último ciclo experimental do próprio APD.

    integer: repete round(P) amostras, sem corrigir deriva acumulada.
    compensated: fronteiras de bloco round(k*P), sem interpolar valores;
                 blocos longos usam uma amostra extra da referência.
    linear: usa fase fracionária exata e interpola apenas a referência.
    end_index é inclusivo; a referência padrão termina no fim do arquivo.
    """
    y = np.asarray(signal, dtype=float)
    if y.ndim != 1 or not np.all(np.isfinite(y)) or not np.isfinite(dark):
        raise ValueError('Sinal APD inválido.')
    if not np.isfinite(rate) or not np.isfinite(frequency) or rate <= 0 or frequency <= 0:
        raise ValueError('Taxa e frequência devem ser positivas.')
    if method not in NORMALIZATION_METHODS:
        raise ValueError('Método de normalização desconhecido.')
    p = float(rate / frequency)
    if p < 2:
        raise ValueError('Período com menos de duas amostras.')
    end = len(y)-1 if end_index is None else int(end_index)
    if end >= len(y) or end < 0:
        raise ValueError('Fim da referência inválido.')
    p_int = int(np.floor(p+.5))
    effective = float(p_int) if method == 'integer' else p
    start = end-effective
    indices = np.arange(len(y), dtype=np.int64)
    distance = end-indices
    if method == 'integer':
        first = end-p_int+1
        mapped = end-np.remainder(distance, p_int)
    elif method == 'compensated':
        # round(k*P) usa arredondamento half-up inclusive para k negativo.
        # Diferenças entre fronteiras alternam floor(P) e ceil(P).
        k = np.floor((distance+.5)/p).astype(np.int64)
        boundary = np.floor(k*p+.5).astype(np.int64)
        # Corrige eventual empate numérico na fronteira.
        k = np.where(boundary > distance, k-1, k)
        boundary = np.floor(k*p+.5).astype(np.int64)
        next_boundary = np.floor((k+1)*p+.5).astype(np.int64)
        boundary = np.where(distance >= next_boundary, next_boundary, boundary)
        first = end-int(np.ceil(p))+1
        mapped = end-(distance-boundary)
    else:
        first = int(np.floor(start))
        mapped = end-np.remainder(distance.astype(float), p)
        in_ref = (indices > start) & (indices <= end)
        mapped[in_ref] = indices[in_ref]
    if first < 0:
        raise ValueError('Não há um período completo para a referência.')
    ref_i = np.arange(first, end+1)
    ref_y = y[ref_i]-dark
    eps = max(1e-12, 1e-6*np.max(np.abs(ref_y)))
    if np.any(ref_y <= eps):
        raise ValueError('Referência APD nula, negativa ou muito próxima de zero.')
    if method == 'linear':
        repeated = np.interp(mapped, ref_i, ref_y)
    else:
        if np.any(mapped < first) or np.any(mapped > end):
            raise RuntimeError('Mapeamento de fase fora da referência.')
        repeated = y[mapped]-dark
    transmission = (y-dark)/repeated
    # Diagnóstico de fechamento do ciclo, não uma correção dos dados.
    start_value = (np.interp(start, np.arange(len(y)), y)-dark
                   if start >= 0 else ref_y[0])
    seam = float((ref_y[-1]-start_value)/np.mean(ref_y))
    return dict(transmission=transmission, absorption=1-transmission,
                reference=repeated, reference_start=max(0., start), reference_end=end,
                period_samples=p, effective_period_samples=effective,
                seam_relative=seam, method=method, frequency=frequency,
                mapped_indices=mapped, reference_indices=ref_i, reference_values=ref_y)


# ============================================================================
# Estimativa automática e manual da referência I₀
# ============================================================================

# Baselines para sinais de APD (somente visualizacao nesta etapa).
#
# A baseline automatica estima uma envoltoria superior por percentil movel,
# seguido de suavizacao gaussiana; os dados originais NAO sao alterados.
# A baseline manual interpola pontos escolhidos pelo usuario usando PCHIP.
#
# Nao calcula densidade optica, nao normaliza a transmissao e nao presume
# que um baseline selecionado automaticamente represente I0 fisico.


# Valida dimensões, finitude e ordem temporal antes de estimar a baseline.
def _validate(t, signal):
    t = np.asarray(t, dtype=float).ravel()
    y = np.asarray(signal, dtype=float).ravel()
    if t.size < 5 or t.size != y.size:
        raise ValueError('Baseline exige pelo menos 5 amostras de tempo e sinal.')
    if not np.isfinite(t).all() or not np.isfinite(y).all():
        raise ValueError('O intervalo de baseline contem NaN ou infinito.')
    if not (np.diff(t) > 0).all():
        raise ValueError('Os tempos devem ser estritamente crescentes.')
    return t, y


def baseline_superior(t, signal, janela_ms=0.22, percentil=90,
                      suavizacao_ms=0.035):
    """Envoltoria superior para absorcoes (minimos) em tensao.

    A janela e um tamanho temporal, nao o numero de amostras. O percentil
    seleciona os valores mais altos em cada vizinhanca, de modo que quedas
    estreitas tenham menos influencia. A suavizacao limita rugosidade.

    Atencao: nao e garantia de I0. Quedas mais largas que a janela, bordas
    e variacoes de potencia podem exigir pontos escolhidos manualmente.
    """
    t, y = _validate(t, signal)
    if janela_ms <= 0 or not (50 <= percentil <= 99.9) or suavizacao_ms < 0:
        raise ValueError('Janela > 0, percentil 50..99.9, suavizacao >= 0.')
    dt = float(np.median(np.diff(t)))
    # +1 para que a janela seja impar e mantenha sua posicao central.
    size = max(3, int(round(janela_ms * 1e-3 / dt)))
    size = min(size, len(t))
    if size % 2 == 0:
        size = max(3, size-1)
    upper = percentile_filter(y, percentile=float(percentil),
                              size=size, mode='reflect')
    sigma = suavizacao_ms * 1e-3 / dt
    if sigma >= 0.5:
        upper = gaussian_filter1d(upper, sigma=sigma, mode='reflect',
                                  truncate=3.5)
    return np.asarray(upper, dtype=float)


def baseline_pontos(t, pontos):
    """Interpolacao por PCHIP, sem oscilacoes espurias de spline cubica.

    'pontos' contem pares (tempo_s, tensao_V). Requer dois ou mais pontos,
    ordenados internamente. Pontos fora do intervalo sao rejeitados.
    Fora da faixa dos pontos a baseline usa valor constante: convem
    colocar um ponto em cada extremidade da regiao selecionada.
    """
    t = np.asarray(t, dtype=float).ravel()
    points = np.asarray(pontos, dtype=float)
    if t.size < 2 or not (np.diff(t) > 0).all():
        raise ValueError('Tempo invalido.')
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2:
        raise ValueError('Use pelo menos dois pontos para a baseline manual.')
    if not np.isfinite(points).all():
        raise ValueError('Pontos da baseline contem NaN/inf.')
    points = points[np.argsort(points[:, 0])]
    if np.any(np.diff(points[:,0]) <= 0):
        raise ValueError('Pontos de tempo duplicados.')
    if points[0,0] < t[0] or points[-1,0] > t[-1]:
        raise ValueError('Pontos manuais devem estar dentro do intervalo.')
    if len(points) == 2:
        return np.interp(t, points[:,0], points[:,1])
    curve = PchipInterpolator(points[:,0], points[:,1], extrapolate=False)
    b = np.asarray(curve(np.clip(t, points[0,0], points[-1,0])), dtype=float)
    return b


# ============================================================================
# Cálculo da densidade óptica
# ============================================================================

# Calculo inicial da densidade optica, a partir de um sinal e sua baseline.
#
# OD = -ln(I / I0), utilizando logaritmo natural (np.log).
#
# A rotina nao altera sinal/baseline, nao remove offsets eletricos e nao
# interpole pontos invalidos. Para que o resultado seja uma OD fisica,
# I e I0 devem ser proporcionais a intensidades opticas positivas, apos
# correcoes de fundo apropriadas.


def densidade_optica(sinal, baseline):
    """Retorna (od, n_invalidos) com NaN onde I ou I0 nao forem positivos.

    Os arrays devem ter o mesmo comprimento. Valores de OD negativos sao
    preservados (podem indicar baseline abaixo do sinal ou ruidos), sem
    cortes/retificacoes que distorcam os dados.
    """
    y = np.asarray(sinal, dtype=float)
    b = np.asarray(baseline, dtype=float)
    if y.ndim != 1 or b.ndim != 1 or y.shape != b.shape:
        raise ValueError('Sinal e baseline devem ser vetores do mesmo tamanho.')
    if y.size == 0:
        raise ValueError('Nao ha pontos para calcular a densidade optica.')

    od = np.full(y.shape, np.nan, dtype=float)
    valido = np.isfinite(y) & np.isfinite(b) & (y > 0) & (b > 0)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        # log(I) - log(I0) perde menos precisao em relacoes extremas.
        od[valido] = np.log(b[valido]) - np.log(y[valido])
    return od, int(np.count_nonzero(~valido))


# ============================================================================
# Conversão e agrupamento das varreduras em frequência
# ============================================================================

# Selecao de varreduras independentes e conversao segura para detuning.
#
# Utiliza uma UNICA calibracao global de Fabry-Perot (em MHz relativos) e
# as duas OD calculadas a partir das baselines dos mesmos dados. Nao ajusta
# picos individuais, nao reescalona as varreduras e nao determina zero atomico.


# Guarda uma varredura calibrada, com tempos, frequências e OD dos dois canais.
@dataclass
class ConjuntoCalibrado:
    tempo_s: np.ndarray
    frequencia_mhz: np.ndarray
    od_longitudinal: np.ndarray
    od_transversal: np.ndarray
    sentido: str
    n_total: int
    n_calibrados: int
    n_longitudinal: int
    n_transversal: int

    def detuning(self, referencia_mhz: float = 0.0,
                 sinal: int = +1) -> np.ndarray:
        """Detuning RELATIVO: sinal*(freq_FP - origem_FP).

        O FP fornece escala, nao a identificacao da linha 174Yb nem o sinal fisico da varredura.
        O sinal do laser em relacao ao PZT deve ser definido experimentalmente.
        """
        if sinal not in (+1, -1):
            raise ValueError('sinal deve ser +1 ou -1.')
        return sinal * (self.frequencia_mhz - float(referencia_mhz))


def extrair_conjunto(
    tempo_s, od_longitudinal, od_transversal, frequencia_mhz,
    inicio_s: float, fim_s: float, *, min_pontos: int = 20,
    cobertura_minima: float = 0.60
) -> ConjuntoCalibrado:
    """Extrai uma varredura monotônica sem extrapolar a calibracao.

    Todos os vetores sao amostrados sobre o mesmo tempo absoluto de aquisicao.
    A frequencia_mhz deve ser gerada pelo ajuste GLOBAL do FP, sendo NaN onde
    o ajuste nao valida a extrapolacao. Os valores das duas OD sao preservados,
    inclusive OD negativa ou NaN. O retorno e ordenado por frequencia crescente
    para comparar rampas de subida e descida da mesma transicao.

    Rejeita regioes que atravessam a inversao da rampa: nao confunde duas
    varreduras sucessivas com um unico espectro.
    """
    t = np.asarray(tempo_s, dtype=float)
    y1 = np.asarray(od_longitudinal, dtype=float)
    y2 = np.asarray(od_transversal, dtype=float)
    f = np.asarray(frequencia_mhz, dtype=float)
    if any(a.ndim != 1 or len(a) != len(t) for a in (t, y1, y2, f)):
        raise ValueError('Tempo, duas ODs e frequencia devem ter dimensoes iguais.')
    if len(t) < min_pontos or not np.all(np.isfinite(t)) or not np.all(np.diff(t) > 0):
        raise ValueError('O eixo temporal deve ser valido e estritamente crescente.')
    if not (np.isfinite(inicio_s) and np.isfinite(fim_s) and inicio_s < fim_s):
        raise ValueError('Intervalo temporal invalido.')
    sel = (t >= inicio_s) & (t <= fim_s)
    n_total = int(np.count_nonzero(sel))
    if n_total < min_pontos:
        raise ValueError(f'O conjunto tem somente {n_total} amostras. Amplie a selecao.')
    good = sel & np.isfinite(f)
    n_validos = int(np.count_nonzero(good))
    if n_validos < min_pontos or n_validos/n_total < cobertura_minima:
        raise ValueError(
            f'Calibracao de FP valida para apenas {n_validos}/{n_total} pontos '
            'neste conjunto. Ajuste o FP numa regiao que contenha os conjuntos '
            'e evite extrapolar perto da reversao da rampa.')

    f_validos = f[good]
    diferencias = np.diff(f_validos)
    # Uma rampa deve ter um unico sentido, independentemente de ter sido
    # adquirida como varredura crescente ou decrescente em frequencia.
    tolerancia = max(1e-9, 1e-8*max(1.0, np.ptp(f_validos)))
    n_cresc = np.count_nonzero(diferencias > tolerancia)
    n_decresc = np.count_nonzero(diferencias < -tolerancia)
    if min(n_cresc, n_decresc) > max(2, 0.02*(n_cresc+n_decresc)):
        raise ValueError(
            'A regiao atravessa uma inversao de varredura (frequencia nao '
            'monotonica). Selecione uma unica subida ou descida.')
    if n_cresc + n_decresc < 5 or np.ptp(f_validos) < 10:
        raise ValueError('Excursao em frequencia insuficiente para analisar o conjunto.')

    order = np.argsort(f_validos, kind='stable')
    long_od = y1[good][order]
    trans_od = y2[good][order]
    return ConjuntoCalibrado(
        tempo_s=t[good][order].copy(),
        frequencia_mhz=f_validos[order].copy(),
        od_longitudinal=long_od.copy(),
        od_transversal=trans_od.copy(),
        sentido='crescente' if n_cresc > n_decresc else 'decrescente',
        n_total=n_total, n_calibrados=n_validos,
        n_longitudinal=int(np.count_nonzero(np.isfinite(long_od))),
        n_transversal=int(np.count_nonzero(np.isfinite(trans_od))),
    )


def media_conjuntos(conjuntos: list[ConjuntoCalibrado], *, max_pontos: int = 1500):
    """Media/desvio padrao entre medidas no eixo FP comum (sem recentering).

    Retorna (frequencia_MHz, media_long, desvio_long, media_trans, desvio_trans,
    contagem_long, contagem_trans). Interpola SOMENTE na intersecao das faixas
    de frequencia dos grupos e NAO preenche lacunas invalidas das ODs.
    Cada media exige pelo menos duas medidas validas por frequencia.
    """
    if len(conjuntos) < 2:
        raise ValueError('Sao necessarios pelo menos dois conjuntos para calcular a media.')
    lo = max(c.frequencia_mhz[0] for c in conjuntos)
    hi = min(c.frequencia_mhz[-1] for c in conjuntos)
    if hi - lo < 10:
        raise ValueError('As faixas de frequencia nao possuem sobreposicao suficiente.')
    # Resolucao proxima ao passo real, evitando criar informacao artificial.
    spacing = np.median([np.median(np.diff(c.frequencia_mhz)) for c in conjuntos])
    n = int(np.clip(np.ceil((hi-lo)/max(spacing, 1e-6))+1, 25, max_pontos))
    grid = np.linspace(lo, hi, n)

    # Interpola cada conjunto preservando as lacunas de dados inválidos.
    def interp_sem_preencher_lacunas(c, y):
        f = c.frequencia_mhz
        good = np.isfinite(y)
        out = np.full(n, np.nan)
        # Nao interpola atraves de sequencias invalidas consecutivas.
        idx = np.flatnonzero(good)
        if len(idx) < 2:
            return out
        starts = np.r_[0, np.where(np.diff(idx) > 1)[0]+1]
        ends = np.r_[starts[1:], len(idx)]
        for s, e in zip(starts, ends):
            chunk = idx[s:e]
            if len(chunk) < 2:
                continue
            in_range = (grid >= f[chunk[0]]) & (grid <= f[chunk[-1]])
            out[in_range] = np.interp(grid[in_range], f[chunk], y[chunk])
        return out

    # Calcula estatísticas da combinação de conjuntos.
    def stats(channel):
        arrays = np.array([
            interp_sem_preencher_lacunas(c, getattr(c, channel))
            for c in conjuntos
        ], dtype=float)
        count = np.sum(np.isfinite(arrays), axis=0)
        mean = np.full(n, np.nan)
        std = np.full(n, np.nan)
        enough = count >= 2
        # Operar somente nas colunas com pelo menos 2 amostras evita warnings.
        for i in np.flatnonzero(enough):
            vals = arrays[:, i]
            vals = vals[np.isfinite(vals)]
            mean[i] = np.mean(vals)
            std[i] = np.std(vals, ddof=1)
        return mean, std, count

    lm, ls, ln = stats('od_longitudinal')
    tm, ts, tn = stats('od_transversal')
    if np.count_nonzero(np.isfinite(lm) | np.isfinite(tm)) < 10:
        raise ValueError('Nao ha amostras sobrepostas suficientes para a media.')
    return grid, lm, ls, tm, ts, ln, tn

def sentido_modulacao(inicio_s, fim_s, t0, parametros):
    """Classifica intervalo pela fase ajustada do PZT, independente da polaridade FP."""
    f = float(parametros['f'])
    phi = float(parametros['pzt'])
    gain = float(parametros['gain'])
    if not (fim_s > inicio_s and f > 0 and gain > 0):
        raise ValueError('Intervalo ou ajuste de modulação inválido.')
    a, b = (2*np.pi*f*(t-t0)+phi for t in (inicio_s, fim_s))
    # Inversões em pi/2 + k*pi; extremos exatos podem delimitar uma rampa.
    k = np.floor((a-np.pi/2)/np.pi + 1e-10)+1
    if np.pi/2+k*np.pi < b-1e-10:
        raise ValueError('O conjunto atravessa uma inversão da modulação. Selecione uma única rampa.')
    return 'subida' if np.cos((a+b)/2)>0 else 'descida'
