"""Modelos e ajustes de espectros do Yb (sem dependência de Qt).

Versão 0.2 compacta: seções comentadas em português; cálculos preservados.
"""
from __future__ import annotations

# Dependências externas e módulos internos consolidados.
from dataclasses import dataclass
import numpy as np
from scipy.special import wofz
from dataclasses import field
from scipy.optimize import least_squares
from scipy.optimize import nnls
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks


# ============================================================================
# Modelo físico: constantes, transições isotópicas/hiperfinas, perfis e conversões
# ============================================================================

# Modelo gaussiano do 399 nm do Yb: sem ajuste a dados experimentais.
#
# Adaptação do modelo do Mathematica fornecido pelo usuário.
# Eixo: nu = nu_laser - nu(174Yb em repouso), em MHz.
# Shifts: s_i = nu_i - nu_174 (tabela fornecida pelo usuário, em MHz).
#
# nu0_mhz é EXCLUSIVAMENTE o shift da transição principal 174Yb;
# modificá-lo desloca todas as outras linhas sem alterar suas separações.
#
# Transversal:
#    OD_perp(nu) = C + A sum_i b_i exp[-(nu - nu0 - s_i)^2/(2 sigma^2)]
#
# Longitudinal (UMA curva, SOMA co + contra):
#    OD_parallel(nu) = C + A sum_i b_i * [
#        exp(-(nu - nu0 - s_i - dw)^2/(2 sigma^2)) +
#        exp(-(nu - nu0 - s_i + dw)^2/(2 sigma^2)) ]
#
# NOTA SOBRE O SINAL: No Mathematica, o usuário escreveu (nu + DeltaNu - nu0 +/- dw).
# Para a convenção desta tabela (shift s_i = nu_i - nu_174), temos DeltaNu = -s_i.
# Isto preserva exatamente a forma funcional e põe os picos nos shifts físicos da tabela.
#
# O símbolo DeltaOmega (dw) aqui é um deslocamento de FREQUÊNCIA COMUM em MHz,
# NÃO uma frequência angular em rad/s. Se fosse angular, haveria um fator 2*pi.
#
# A temperatura cinética 1D equivalente a sigma é: T = (lambda*sigma_Hz)^2*m/kB.
# A velocidade de centro de massa equivalente a dw é: v = lambda*dw_Hz.

KB_J_K = 1.380649e-23
U_KG = 1.66053906660e-27
LAMBDA_NM = 398.7998
MASSA_REFERENCIA_U = 174.0


# Armazena a identificação, o deslocamento em MHz e o peso de uma transição.
@dataclass(frozen=True)
class LinhaYb:
    rotulo: str
    A: int
    deslocamento_mhz: float
    amplitude: float


# Shifts e amplitudes relativas da tabela recebida do usuário (174Yb = 0 MHz).
LINHAS = (
    LinhaYb('176Yb', 176, -509.310, 0.4040),
    LinhaYb('173Yb, F\'=5/2', 173, -253.418, 0.1682),
    LinhaYb('174Yb', 174, 0.000, 1.0000),
    LinhaYb('173Yb, F\'=3/2', 173, +515.975, 0.1122),
    LinhaYb('172Yb', 172, +533.309, 0.6820),
    LinhaYb('173Yb, F\'=7/2', 173, +587.986, 0.2243),
    LinhaYb('171Yb, F\'=3/2', 171, +832.436, 0.2971),
    LinhaYb('171Yb, F\'=1/2', 171, +1153.696, 0.1486),
    LinhaYb('170Yb', 170, +1192.393, 0.0948),
    LinhaYb('168Yb', 168, +1887.400, 0.0040),
)


# Valida uma grandeza escalar estritamente positiva.
def _positive(value, name):
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f'{name} deve ser positivo e finito.')
    return value


# Converte uma grandeza para float e rejeita valores não finitos.
def _real(value, name):
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f'{name} deve ser finito.')
    return value


# Converte o eixo de frequência em vetor numérico e verifica sua validade.
def _x_axis(nu_mhz):
    x = np.asarray(nu_mhz, dtype=float)
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        raise ValueError('O eixo de frequencia deve ser um vetor 1D finito.')
    return x


def gaussiana(nu_mhz, centro_mhz, sigma_mhz_val):
    """Gaussiana de altura 1, não normalizada pela área."""
    sigma = _positive(sigma_mhz_val, 'sigma')
    return np.exp(-0.5 * ((np.asarray(nu_mhz, dtype=float) - centro_mhz) / sigma) ** 2)


def voigt_altura_1(nu_mhz, centro_mhz, sigma_mhz_val, gamma_mhz_val):
    """Voigt V(nu)/V(centro), com pico unitário; gamma é HWHM lorentziana.

    V = Re[wofz((nu-centro+i*gamma)/(sigma*sqrt(2)))]/(sigma*sqrt(2*pi)).
    Quando gamma=0 o perfil coincide com a gaussiana de altura 1.
    """
    sigma = _positive(sigma_mhz_val, 'sigma')
    gamma = _real(gamma_mhz_val, 'gamma')
    if gamma < 0:
        raise ValueError('gamma da Voigt deve ser >= 0.')
    axis = np.asarray(nu_mhz, dtype=float)
    z = (axis - centro_mhz + 1j * gamma) / (sigma * np.sqrt(2))
    top = np.real(wofz(z))
    peak = float(np.real(wofz(1j * gamma / (sigma * np.sqrt(2)))))
    if peak <= 0 or not np.isfinite(peak):
        raise ValueError('Normalização da Voigt inválida.')
    return top / peak


# Seleciona a Gaussiana ou Voigt normalizada em altura; gamma é a HWHM lorentziana.
def perfil_unitario(nu_mhz, centro_mhz, sigma_mhz_val, *,
                     perfil='gaussiana', gamma_mhz=0.0):
    if perfil == 'gaussiana':
        return gaussiana(nu_mhz, centro_mhz, sigma_mhz_val)
    if perfil == 'voigt':
        return voigt_altura_1(nu_mhz, centro_mhz, sigma_mhz_val, gamma_mhz)
    raise ValueError('Perfil deve ser gaussiana ou voigt.')


def temperatura_de_sigma(sigma_mhz_val, massa_u=MASSA_REFERENCIA_U,
                         lambda_nm=LAMBDA_NM):
    """T [K] equivalente a sigma [MHz], componente da velocidade no feixe."""
    sigma = _positive(sigma_mhz_val, 'sigma')
    massa = _positive(massa_u, 'massa_u') * U_KG
    lam = _positive(lambda_nm, 'lambda_nm') * 1e-9
    return (lam * sigma * 1e6) ** 2 * massa / KB_J_K


def sigma_mhz(temperatura_k, massa_u=MASSA_REFERENCIA_U,
              lambda_nm=LAMBDA_NM):
    """sigma [MHz] equivalente a uma temperatura 1D [K]."""
    temp = _positive(temperatura_k, 'temperatura')
    massa = _positive(massa_u, 'massa_u') * U_KG
    lam = _positive(lambda_nm, 'lambda_nm') * 1e-9
    return np.sqrt(KB_J_K * temp / massa) / lam / 1e6


def deslocamento_doppler_mhz(velocidade_m_s, lambda_nm=LAMBDA_NM):
    """dw [MHz] = v/lambda; v em m/s. Retém o sinal de v."""
    v = _real(velocidade_m_s, 'velocidade')
    lam = _positive(lambda_nm, 'lambda_nm') * 1e-9
    return v / lam / 1e6


def velocidade_de_deslocamento(delta_omega_mhz, lambda_nm=LAMBDA_NM):
    """v [m/s] = lambda * dw_Hz. dw em MHz (NÃO rad/s)."""
    dw = _real(delta_omega_mhz, 'delta_omega')
    return (_positive(lambda_nm, 'lambda_nm') * 1e-9) * (dw * 1e6)


def componentes_transversais(nu_mhz, sigma_mhz_val, nu0_mhz=0.0,
                              delta_omega_trans_mhz=0.0,
                              contrapropagantes=False, perfil='gaussiana', gamma_mhz=0.0):
    """Um perfil por transição, sem deslocamento médio. Argumentos antigos ignorados por compatibilidade."""
    x = _x_axis(nu_mhz)
    sigma = _positive(sigma_mhz_val, 'sigma')
    nu0 = _real(nu0_mhz, 'nu0')
    # Calcula a altura de normalização do perfil usado na avaliação.
    def peak(center):
        return perfil_unitario(x, center, sigma, perfil=perfil, gamma_mhz=gamma_mhz)
    return np.array([
        line.amplitude * peak(nu0 + line.deslocamento_mhz)
        for line in LINHAS])


def componentes_longitudinais(nu_mhz, sigma_mhz_val, nu0_mhz=0.0,
                               delta_omega_mhz=0.0, perfil='gaussiana', gamma_mhz=0.0):
    """Retorna (Nlinhas, Npontos), somando co e contra para cada linha."""
    x = _x_axis(nu_mhz)
    sigma = _positive(sigma_mhz_val, 'sigma')
    nu0 = _real(nu0_mhz, 'nu0')
    dw = _real(delta_omega_mhz, 'delta_omega')
    # Calcula a altura de normalização do perfil usado na avaliação.
    def peak(center):
        return perfil_unitario(x, center, sigma, perfil=perfil, gamma_mhz=gamma_mhz)
    return np.array([
        line.amplitude * (
            peak(nu0 + line.deslocamento_mhz + dw) +
            peak(nu0 + line.deslocamento_mhz - dw)
        ) for line in LINHAS
    ])


def modelo_transversal(nu_mhz, sigma_mhz_val=45.0, nu0_mhz=0.0,
                       amplitude=1.0, offset=0.0, delta_omega_trans_mhz=0.0,
                       contrapropagantes=False, perfil='gaussiana', gamma_mhz=0.0):
    """Transversal sem deslocamento médio; mantém o alargamento térmico."""
    a = _real(amplitude, 'amplitude')
    c = _real(offset, 'offset')
    return c + a * componentes_transversais(
        nu_mhz, sigma_mhz_val, nu0_mhz, delta_omega_trans_mhz,
        contrapropagantes=contrapropagantes, perfil=perfil, gamma_mhz=gamma_mhz).sum(axis=0)


def modelo_longitudinal(nu_mhz, sigma_mhz_val=45.0, nu0_mhz=0.0,
                         delta_omega_mhz=250.0, amplitude=1.0, offset=0.0,
                         perfil='gaussiana', gamma_mhz=0.0):
    """UMA curva longitudinal: C + A * sum_i b_i * (G_i,co + G_i,contra)."""
    a = _real(amplitude, 'amplitude')
    c = _real(offset, 'offset')
    return c + a * componentes_longitudinais(
        nu_mhz, sigma_mhz_val, nu0_mhz, delta_omega_mhz,
        perfil=perfil, gamma_mhz=gamma_mhz
    ).sum(axis=0)


# Compatibilidade com scripts anteriores que usavam espectro/componentes(T).
# Adaptador da API anterior: calcula componentes a partir de temperatura e velocidade.
def componentes(x_mhz, temperatura_k, velocidade_m_s=0.0,
                geometria='transversal', lambda_nm=LAMBDA_NM):
    if abs(lambda_nm - LAMBDA_NM) > 1e-12:
        raise ValueError('Para outro comprimento de onda, utilize as funções explícitas.')
    sigma = sigma_mhz(temperatura_k)
    dw = deslocamento_doppler_mhz(velocidade_m_s)
    if geometria == 'transversal':
        return componentes_transversais(x_mhz, sigma)
    if geometria == 'longitudinal':
        return componentes_longitudinais(x_mhz, sigma, delta_omega_mhz=dw)
    if geometria in ('co', 'contra'):
        x = _x_axis(x_mhz)
        delta = dw if geometria == 'co' else -dw
        return np.array([
            ln.amplitude * gaussiana(x, ln.deslocamento_mhz + delta, sigma)
            for ln in LINHAS
        ])
    raise ValueError('geometria deve ser transversal, longitudinal, co ou contra.')


# Soma as contribuições das transições na geometria solicitada.
def espectro(x_mhz, temperatura_k, velocidade_m_s=0.0,
             geometria='transversal', lambda_nm=LAMBDA_NM):
    return componentes(x_mhz, temperatura_k, velocidade_m_s,
                      geometria, lambda_nm).sum(axis=0)


# ============================================================================
# Prévia e otimização espectroscópica conjunta
# ============================================================================

# Ajuste de OD do Yb com perfis Gaussiano ou Voigt.
#
# Não altera os shifts relativos nem identifica automaticamente isótopos.
# Usa os modelos modelo_transversal/modelo_longitudinal deste módulo.
#
# Parâmetros NÃO lineares: nu0 (shift global do 174Yb), sigma_trans,
# sigma_long e delta_omega longitudinal (módulo). Doppler médio transversal fixo em zero.
# As amplitudes de ambos os canais e, de
# maneira opcional, os offsets de OD são parâmetros lineares calculados
# analiticamente a cada passo da otimização (projeção variável).
#
# A conversão T<->sigma e v_cm<->delta_omega segue as conversões deste módulo.
# É um modelo cinemático simplificado; não estima erros sistemáticos de FP,
# linha natural, bombeamento óptico ou incertezas absolutas.


# Parâmetros iniciais em MHz e perfil de linha; constantes de geometria são impostas na inicialização.
@dataclass(frozen=True)
class Palpites:
    nu0_mhz: float = 0.0
    sigma_trans_mhz: float = 45.0
    sigma_long_mhz: float = 45.0
    delta_omega_mhz: float = 250.0
    delta_omega_trans_mhz: float = 0.0
    trans_contrapropagante: bool = False
    perfil: str = 'gaussiana'
    gamma_trans_mhz: float = 14.565
    gamma_long_mhz: float = 14.565

    # Impõe Doppler transversal médio nulo e largura lorentziana conforme o perfil escolhido.
    def __post_init__(self):
        # Campos legados: mantidos em zero/False para compatibilidade de exportação.
        object.__setattr__(self, "delta_omega_trans_mhz", 0.0)
        object.__setattr__(self, "trans_contrapropagante", False)
        # Constante física do modelo, inclusive quando chamada fora da GUI.
        gamma = 14.565 if self.perfil == "voigt" else 0.0
        object.__setattr__(self, "gamma_trans_mhz", gamma)
        object.__setattr__(self, "gamma_long_mhz", gamma)


# Resultado numérico, curvas nos eixos originais, indicadores de qualidade e alertas.
@dataclass
class ResultadoFit:
    params: dict
    curva_longitudinal: np.ndarray
    curva_transversal: np.ndarray
    r2_longitudinal: float
    r2_transversal: float
    success: bool
    message: str
    nfev: int
    used_longitudinal: bool
    used_transversal: bool
    alerta: str


# Valida eixo e OD; a máscara separa pontos finitos das lacunas de OD.
def _validate(x_mhz, y_od):
    x = np.asarray(x_mhz, dtype=float)
    y = np.asarray(y_od, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or x.shape != y.shape:
        raise ValueError('Detuning e OD devem ser vetores 1D de igual comprimento.')
    if not np.isfinite(x).all():
        raise ValueError('Detuning contem valores nao finitos.')
    good = np.isfinite(y)
    return x, y, good


def _project_linear(shape, values, allow_offset):
    """Solução exata LS de A >= 0 e C livre (opcional), dado formato espectral."""
    z = np.asarray(shape, dtype=float)
    y = np.asarray(values, dtype=float)
    if len(y) < 2:
        return 0.0, 0.0
    if allow_offset:
        zm = float(np.mean(z))
        ym = float(np.mean(y))
        zc, yc = z - zm, y - ym
        den = float(np.dot(zc, zc))
        amp = max(0.0, float(np.dot(zc, yc) / den)) if den > 1e-24 else 0.0
        return amp, ym - amp * zm
    den = float(np.dot(z, z))
    amp = max(0.0, float(np.dot(z, y) / den)) if den > 1e-24 else 0.0
    return amp, 0.0


# Gera o espectro de amplitude unitária do canal; espelhamento legado atua só no modelo.
def _shape(x, p: Palpites, channel, mirror_model=False):
    # Reflete os deslocamentos isotópicos em torno da referência 174Yb (nu0).
    # NÃO modifica o eixo experimental x nem a OD medida.
    x_model = 2 * p.nu0_mhz - x if mirror_model else x
    if channel == 'long':
        return modelo_longitudinal(
            x_model, sigma_mhz_val=p.sigma_long_mhz,
            nu0_mhz=p.nu0_mhz, delta_omega_mhz=p.delta_omega_mhz,
            amplitude=1.0, offset=0.0, perfil=p.perfil, gamma_mhz=p.gamma_long_mhz)
    if channel == 'trans':
        return modelo_transversal(
            x_model, sigma_mhz_val=p.sigma_trans_mhz,
            nu0_mhz=p.nu0_mhz,
            amplitude=1.0, offset=0.0, perfil=p.perfil, gamma_mhz=p.gamma_trans_mhz)
    raise ValueError('Canal invalido.')


def sobreposicao_manual(x_mhz, od_long, od_trans, palpites: Palpites,
                        *, allow_offset=False, mirror_model=False,
                        fixed_coefficients=None):
    """Curvas de PREVISUALIZAÇÃO, com opção de congelar amplitudes e offsets.

    A amplitude é reestimada só para colocar o formato teórico na escala de OD.
    Isso evita editar A longitudinal na aba de simulação (onde é fixo em 1).
    """
    x, yl, gl = _validate(x_mhz, od_long)
    _, yt, gt = _validate(x_mhz, od_trans)
    z_l = _shape(x, palpites, 'long', mirror_model=mirror_model)
    z_t = _shape(x, palpites, 'trans', mirror_model=mirror_model)
    if fixed_coefficients is not None:
        al = float(fixed_coefficients['A_long'])
        at = float(fixed_coefficients['A_trans'])
        cl = float(fixed_coefficients['C_long'])
        ct = float(fixed_coefficients['C_trans'])
    else:
        al, cl = _project_linear(z_l[gl], yl[gl], allow_offset) if gl.sum() > 2 else (0.0, 0.0)
        at, ct = _project_linear(z_t[gt], yt[gt], allow_offset) if gt.sum() > 2 else (0.0, 0.0)
    return (al * z_l + cl, at * z_t + ct,
            {'A_long': al, 'A_trans': at, 'C_long': cl, 'C_trans': ct})


# Calcula R² usando apenas pontos válidos da OD.
def _r2(y, pred):
    ok = np.isfinite(y)
    if ok.sum() < 3:
        return float('nan')
    yy, ff = y[ok], pred[ok]
    den = float(np.sum((yy - yy.mean()) ** 2))
    return float(1 - np.sum((yy - ff) ** 2) / den) if den > 1e-18 else float('nan')


def ajustar_picos_transversais(x_mhz, od_trans, palpites: Palpites,
                              *, allow_offset=False, mirror_model=False,
                              max_pts=4500):
    """Detecta máximos experimentais e ajusta uma gaussiana LIVRE por pico.

    Centros, sigmas e amplitudes são independentes. Shifts isotópicos não
    restringem a posição: a identificação atômica é uma etapa separada.
    """
    x, y, good = _validate(x_mhz, od_trans)
    if good.sum() < 25 or np.ptp(x) < 50:
        raise ValueError('É necessária uma faixa transversal com pelo menos 25 pontos e 50 MHz.')
    if palpites.sigma_trans_mhz <= 0:
        raise ValueError('Sigma transversal deve ser positivo.')
    keep = np.flatnonzero(good)
    if len(keep) > max_pts:
        keep = keep[np.linspace(0, len(keep)-1, max_pts).astype(int)]
    xs, ys = x[keep], y[keep]
    order = np.argsort(xs)
    xs, ys = xs[order], ys[order]
    dx = max(float(np.median(np.diff(xs))), 1e-6)
    smoothed = gaussian_filter1d(ys, sigma=max(1.0, 12.0 / dx))
    baseline = float(np.percentile(smoothed, 12))
    dynamic = float(np.percentile(smoothed, 98) - baseline)
    peaks, properties = find_peaks(
        smoothed, prominence=max(dynamic * 0.13, 1e-8),
        distance=max(1, int(115.0 / dx)),
        height=baseline + 0.16 * dynamic)
    if len(peaks) == 0:
        raise ValueError('Nenhum pico transversal suficientemente destacado foi detectado.')
    if len(peaks) > 12:
        strongest = np.argsort(properties['prominences'])[-12:]
        peaks = peaks[strongest]
    centers0 = np.sort(xs[peaks])
    count = len(centers0)
    # Janelas independentes de cada pico, limitadas pelos pontos médios para
    # impedir a troca de identidade entre gaussianas vizinhas.
    centers_lo = centers0 - 95.0
    centers_hi = centers0 + 95.0
    if count > 1:
        mid = (centers0[:-1] + centers0[1:]) / 2
        centers_lo[1:] = np.maximum(centers_lo[1:], mid)
        centers_hi[:-1] = np.minimum(centers_hi[:-1], mid)
    widths0 = np.full(count, np.clip(palpites.sigma_trans_mhz, 12, 180))
    is_voigt = palpites.perfil == 'voigt'
    gammas0 = np.full(count, palpites.gamma_trans_mhz)

    # Monta a matriz de componentes individuais para o ajuste legado de picos livres.
    def components(axis, centers, widths, gammas=None):
        if not is_voigt:
            return np.exp(-0.5 * ((axis[:, None] - centers) / widths)**2)
        return np.column_stack([
            perfil_unitario(axis, cc, ss, perfil='voigt', gamma_mhz=gg)
            for cc, ss, gg in zip(centers, widths, gammas)])

    # Determina amplitudes não negativas para a forma espectral fornecida.
    def amplitudes(g, target):
        if allow_offset:
            # Centralização elimina o offset livre sem relaxar A_i >= 0.
            a, _ = nnls(g - g.mean(axis=0), target - target.mean())
            c = float(target.mean() - g.mean(axis=0) @ a)
        else:
            a, _ = nnls(g, target)
            c = 0.0
        return a, c

    scale = max(float(np.percentile(ys, 95)-np.percentile(ys, 5)),
                float(np.std(ys)), 1e-5)

    # Constrói o vetor de resíduos para o otimizador; os parâmetros lineares são projetados.
    def residual(q):
        g = components(xs, q[:count], q[count:2*count], gammas0)
        a, c = amplitudes(g, ys)
        return (g @ a + c - ys) / scale / np.sqrt(len(ys))

    p0 = np.r_[centers0, widths0]
    lower = np.r_[centers_lo, np.full(count, 8.0)]
    upper = np.r_[centers_hi, np.full(count, 350.0)]
    opt = least_squares(residual, p0,
                         bounds=(lower, upper),
                        loss='soft_l1', f_scale=.035, max_nfev=450,
                        x_scale='jac')
    fitted_centers = opt.x[:count]
    fitted_widths = opt.x[count:2*count]
    fitted_gammas = gammas0
    g_full = components(x, fitted_centers, fitted_widths, fitted_gammas)
    a, c = amplitudes(components(xs, fitted_centers, fitted_widths, fitted_gammas), ys)
    prediction = g_full @ a + c
    params = dict(vars(palpites))
    params.update(sigma_trans_mhz=float('nan'),
                  delta_omega_trans_mhz=0.0,
                  T_trans_K=float('nan'), v_trans_m_s=float('nan'),
                  doppler_transversal='nao_parametrizado_centros_livres',
                  A_trans=float(sum(a)), C_trans=c,
                  A_long=float('nan'), C_long=float('nan'),
                  T_long_K=float('nan'), v_cm_m_s=float('nan'),
                   picos_transversais=[
                      {'pico': i + 1, 'perfil': palpites.perfil,
                       'centro_mhz': float(center), 'sigma_mhz': float(width),
                        'gamma_mhz': float(gamma),
                       'temperatura_equivalente_k': float(temperatura_de_sigma(width)),
                       'amplitude': float(amp)}
                       for i, (center, width, gamma, amp) in enumerate(
                           zip(fitted_centers, fitted_widths, fitted_gammas, a))])
    if not is_voigt:
        params['gaussianas_transversais'] = params['picos_transversais']
    warnings = []
    if not opt.success:
        warnings.append('otimização não convergiu')
    if any(np.isclose(fitted_widths, 8, atol=.1)) or any(np.isclose(fitted_widths, 350, atol=1)):
        warnings.append('largura no limite do ajuste')
    return ResultadoFit(
        params=params, curva_longitudinal=np.full_like(x, np.nan),
        curva_transversal=prediction, r2_longitudinal=float('nan'),
        r2_transversal=_r2(y, prediction), success=bool(opt.success),
        message=str(opt.message), nfev=int(opt.nfev),
        used_longitudinal=False, used_transversal=True,
        alerta='; '.join(warnings))


def ajustar_gaussianas_transversais(x_mhz, od_trans, palpites: Palpites,
                                    *, allow_offset=False, mirror_model=False,
                                    max_pts=4500):
    """Compatibilidade: ajuste antigo com perfil explicitamente gaussiano."""
    from dataclasses import replace
    return ajustar_picos_transversais(x_mhz, od_trans,
        replace(palpites, perfil='gaussiana'), allow_offset=allow_offset,
        mirror_model=mirror_model, max_pts=max_pts)


def ajustar_espectros(x_mhz, od_long, od_trans, palpites: Palpites,
                       *, usar_long=True, usar_trans=True, allow_offset=False,
                       max_pts=4500, janela_nu0_mhz=900.0,
                       mirror_model=False):
    """Faz UM ajuste conjunto dos dois canais com shift nu0 compartilhado.

    O espectro longitudinal é soma CO+CONTRA e portanto extrai só |v_cm|.
    sigma_long e sigma_trans são independentes; amplitudes também.
    Num ajuste só transversal, nu0 é livre: o Doppler médio é fixo em zero.
    Se apenas um canal for escolhido, parâmetros exclusivos do outro são
    mantidos nos valores iniciais, sem serem reportados como ajustados.
    """
    if not (usar_long or usar_trans):
        raise ValueError('Habilite ao menos um canal para ajustar.')
    x, yl, gl = _validate(x_mhz, od_long)
    _, yt, gt = _validate(x_mhz, od_trans)
    if (usar_long and gl.sum() < 25) or (usar_trans and gt.sum() < 25):
        raise ValueError('Poucos pontos validos da OD no(s) canal(is) selecionado(s).')
    if np.ptp(x) < 50:
        raise ValueError('Faixa de frequencia muito estreita para este modelo.')
    if min(palpites.sigma_long_mhz, palpites.sigma_trans_mhz) <= 0:
        raise ValueError('Sigma deve ser positivo.')
    if palpites.delta_omega_mhz < 0:
        raise ValueError('Delta_omega deve ser o modulo (>= 0).')
    if palpites.perfil not in ('gaussiana', 'voigt'):
        raise ValueError('Perfil espectral inválido.')

    n = len(x)
    if n > max_pts:
        keep = np.unique(np.linspace(0, n-1, max_pts).astype(int))
        xf, ylf, ytf = x[keep], yl[keep], yt[keep]
    else:
        xf, ylf, ytf = x, yl, yt
    valid = {'long': np.isfinite(ylf), 'trans': np.isfinite(ytf)}
    Y = {'long': ylf, 'trans': ytf}
    active = ([('long', 'sigma_long_mhz'), ('trans', 'sigma_trans_mhz')])
    active = [z for z in active if ((z[0] == 'long' and usar_long) or
                                   (z[0] == 'trans' and usar_trans))]

    # nu0 é ajustável mesmo sem longitudinal: não há Doppler transversal livre.
    fields = ['nu0_mhz'] + [v for _, v in active]
    if usar_long:
        fields.append('delta_omega_mhz')
    initial_dict = dict(vars(palpites))
    p0 = np.array([initial_dict[nm] for nm in fields], float)
    lows, highs = [], []
    for nm in fields:
        if nm == 'nu0_mhz':
            lows.append(palpites.nu0_mhz - janela_nu0_mhz)
            highs.append(palpites.nu0_mhz + janela_nu0_mhz)
        elif nm.startswith('sigma'):
            lows.append(1.0)
            highs.append(2000.0)
        else:
            lows.append(0.0)
            highs.append(2500.0)
    low, high = np.array(lows), np.array(highs)
    p0 = np.clip(p0, low+1e-7, high-1e-7)

    # Balanceamento: cada canal pesa pelo próprio intervalo OD; os dois
    # contribuem de maneira comparável mesmo com ganhos diferentes.
    scales = {}
    for ch, _ in active:
        vals = Y[ch][valid[ch]]
        scales[ch] = max(float(np.percentile(vals, 95)-np.percentile(vals, 5)),
                         float(np.std(vals)), 1e-5)

    # Reconstrói os palpites completos a partir do vetor de parâmetros livres.
    def parameter_obj(p):
        params = initial_dict.copy()
        params.update(dict(zip(fields, p)))
        return Palpites(**params)

    # Constrói o vetor de resíduos para o otimizador; os parâmetros lineares são projetados.
    def residual(p):
        guess = parameter_obj(p)
        rr = []
        for ch, _ in active:
            ok = valid[ch]
            shape = _shape(xf[ok], guess, ch, mirror_model=mirror_model)
            a, c = _project_linear(shape, Y[ch][ok], allow_offset)
            rr.append((a*shape+c-Y[ch][ok])/scales[ch] / np.sqrt(len(shape)))
        return np.concatenate(rr)

    out = least_squares(residual, p0, bounds=(low, high), loss='soft_l1',
                        f_scale=.035, max_nfev=1200,
                        xtol=1e-9, ftol=1e-9, gtol=1e-9,
                        x_scale='jac')
    best = parameter_obj(out.x)
    pred_l, pred_t, coeffs = sobreposicao_manual(
        x, yl, yt, best, allow_offset=allow_offset,
        mirror_model=mirror_model)
    params = dict(vars(best))
    params.update(coeffs)
    params['T_long_K'] = temperatura_de_sigma(best.sigma_long_mhz) if usar_long else float('nan')
    params['T_trans_K'] = temperatura_de_sigma(best.sigma_trans_mhz) if usar_trans else float('nan')
    params['v_cm_m_s'] = velocidade_de_deslocamento(best.delta_omega_mhz) if usar_long else float('nan')
    params['v_trans_m_s'] = 0.0 if usar_trans else float('nan')
    params['doppler_transversal'] = 'fixo_zero' if usar_trans else 'canal_nao_ajustado'
    r_l = _r2(yl, pred_l) if usar_long else float('nan')
    r_t = _r2(yt, pred_t) if usar_trans else float('nan')
    alerts = []
    for name, val, lower, upper in zip(fields, out.x, low, high):
        if (val - lower)/(upper - lower) < .01 or (upper - val)/(upper - lower) < .01:
            alerts.append(f'{name} no limite do ajuste')
    if usar_long and np.isfinite(r_l) and r_l < .7:
        alerts.append('R² longitudinal baixo')
    if usar_trans and np.isfinite(r_t) and r_t < .7:
        alerts.append('R² transversal baixo')
    if usar_long and coeffs['A_long'] <= 0:
        alerts.append('amplitude longitudinal zero')
    if usar_trans and coeffs['A_trans'] <= 0:
        alerts.append('amplitude transversal zero')
    return ResultadoFit(
        params=params, curva_longitudinal=pred_l, curva_transversal=pred_t,
        r2_longitudinal=r_l, r2_transversal=r_t, success=bool(out.success),
        message=str(out.message), nfev=int(out.nfev),
        used_longitudinal=bool(usar_long), used_transversal=bool(usar_trans),
        alerta='; '.join(alerts),
    )
