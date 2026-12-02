"""Leitura, persistência e relatórios, independentes da interface Qt.

Versão 0.2 compacta: seções comentadas em português; cálculos preservados.
"""
from __future__ import annotations

# Dependências externas e módulos internos consolidados.
from dataclasses import dataclass
from pathlib import Path
import unicodedata
import math
import numpy as np
import csv
import io
import json
import re
import zipfile
import textwrap
from physics import perfil_unitario


# ============================================================================
# Leitura de RUN, identificação de canais e metadados
# ============================================================================

# Leitura das runs do LISA. Independente de Qt e dos modelos de fit.


# Normaliza acentos, caixa e espaços para comparar campos do cabeçalho.
def key(text):
    text = unicodedata.normalize('NFKD', text)
    return ' '.join(''.join(c for c in text if not unicodedata.combining(c)).casefold().split())


# Representa uma aquisição com cabeçalho, dados, eixo de tempo e avisos de consistência.
@dataclass
class Run:
    path: Path
    title: str
    header: dict
    columns: tuple
    data: np.ndarray
    t: np.ndarray
    kind: str
    dt: float
    warnings: tuple

    # Busca um metadado pelo nome normalizado, com valor alternativo.
    def get(self, name, default='Não informado'):
        wanted = key(name)
        return next((v for k, v in self.header.items() if key(k) == wanted), default)

    # Retorna a coluna de dados correspondente ao nome do canal.
    def column(self, name):
        return self.data[:, [key(c) for c in self.columns].index(key(name))]

    # Verifica se o cabeçalho contém o canal solicitado.
    def has_column(self, name):
        return key(name) in [key(c) for c in self.columns]


# Busca um número positivo e finito no cabeçalho.
def _number(header, name):
    for k, v in header.items():
        if key(k) == key(name):
            try:
                n = float(v.replace(',', '.'))
                return n if math.isfinite(n) and n > 0 else None
            except ValueError:
                return None
    return None


def load_run(path, kind='spectroscopy'):
    """Carrega a tabela pelo nome YbLong, sem skiprows fixo.

    kind é explícito: os dois tipos podem conter os mesmos parâmetros no header.
    A consistência do número de pontos com os tempos declarados é verificada.
    """
    if kind not in ('spectroscopy', 'matrix'):
        raise ValueError('Tipo de run inválido.')
    path = Path(path)
    # Os arquivos originais LISA podem estar em Windows-1252 (acentos).
    with path.open('rb') as f:
        title = ''
        header = {}
        columns = None
        for raw in f:
            try:
                line = raw.decode('utf-8-sig').strip()
            except UnicodeDecodeError:
                line = raw.decode('cp1252', errors='replace').strip()
            if not line:
                continue
            cells = tuple(s.strip() for s in line.split('\t'))
            if 'yblong' in [key(c) for c in cells] and ':' not in line:
                columns = cells
                break
            if not title:
                title = line
            if ':' in line and not (line == title and '\t' not in line):
                k, v = line.split(':', 1)
                header[k.strip()] = v.strip()
            elif '\t' in line:
                k, v = line.split('\t', 1)
                header[k.strip()] = v.strip()
        if columns is None:
            raise ValueError('Cabeçalho das colunas não encontrado (YbLong).')
        # Remove tabs finais, mas preserva campos internos para validar a tabela.
        # Entrega as linhas numéricas, removendo apenas separadores finais.
        def numeric_lines():
            for raw in f:
                line = raw.strip(b'\r\n').rstrip(b'\t ')
                if line.strip():
                    yield line
        data = np.loadtxt(numeric_lines(), delimiter='\t', ndmin=2)
    if data.size == 0 or data.shape[0] < 2:
        raise ValueError('A run precisa conter pelo menos duas amostras.')
    if data.shape[1] != len(columns):
        raise ValueError(f'Tabela com {data.shape[1]} colunas, cabeçalho com {len(columns)}.')
    rate = _number(header, 'Acquisition Rate Analog Chanels (Hz)')
    if rate is None:
        rate = _number(header, 'Acquisition Rate Analog Channels (Hz)')
    acquisition_ms = _number(header, 'Acquisition Time (ms)')
    matrix_dt = _number(header, 'intervalo aquisição crescimento matriz (s)')
    matrix_total = _number(header, 'matrix total aquisition time')
    if matrix_total is None:
        matrix_total = _number(header, 'matrix total acquisition time')
    n = len(data)
    dt = matrix_dt if kind == 'matrix' else (1 / rate if rate else None)
    if dt is None:
        raise ValueError('Intervalo da matriz ausente ou inválido.' if kind == 'matrix'
                         else 'Taxa de aquisição analógica ausente ou inválida.')
    expected_spec = acquisition_ms * 1e-3 * rate if acquisition_ms and rate else None
    expected_matrix = matrix_total / matrix_dt if matrix_total and matrix_dt else None
    # Compara o número de amostras observado com o previsto pelo cabeçalho.
    def matches(expected):
        return expected is not None and abs(n - expected) <= max(2, 0.02 * expected)
    expected = expected_matrix if kind == 'matrix' else expected_spec
    other = expected_spec if kind == 'matrix' else expected_matrix
    warnings = []
    if expected is not None and not matches(expected):
        warnings.append(f'O cabeçalho indica aproximadamente {expected:.0f} amostras para este tipo de run, mas o arquivo contém {n}.')
        if matches(other):
            warnings.append('O número de amostras é compatível com o outro tipo de run. Confira se escolheu a aba correta.')
    return Run(path, title, header, columns, data, np.arange(n) * dt, kind, dt, tuple(warnings))


def heat_metadata(path):
    """Only read header; None for absent/nonfinite values, preserve zero."""
    result = {'heat_pulse_duration_ms': None, 'heat_pulse_voltage_V': None}
    if path is None:
        return result
    names = {'heat pulse duration (ms)': 'heat_pulse_duration_ms',
             'heat pulse voltage (v)': 'heat_pulse_voltage_V'}
    with Path(path).open('r', encoding='latin-1') as f:
        for line in f:
            if 'YbLong' in line:
                break
            if ':' not in line:
                continue
            k, v = line.split(':', 1)
            field = names.get(key(k))
            if field:
                try:
                    value = float(v.strip().replace(',', '.'))
                    result[field] = value if math.isfinite(value) else None
                except ValueError:
                    pass
    return result


# Apresenta duração e tensão do pulso de aquecimento, sem inventar valores ausentes.
def heat_label(values):
    # Formata um metadado do pulso e trata informações ausentes.
    def fmt(k, unit):
        try:
            v = float(values.get(k))
            return f'{v:.3f} {unit}' if math.isfinite(v) else 'não informado'
        except (TypeError, ValueError):
            return 'não informado'
    return ('Heat pulse voltage: ' + fmt('heat_pulse_voltage_V', 'V') + ' | ' +
            'Heat pulse duration: ' + fmt('heat_pulse_duration_ms', 'ms'))


# ============================================================================
# Importação e exportação dos conjuntos de OD
# ============================================================================

# Exportacao/importacao independente de RUN dos conjuntos espectrais de OD.
#
# CSV simples: coordenada de detuning ja calculada e as duas ODs, sem
# recalibrar ou reinterpretar automaticamente o eixo ao importar.


FIELDS = ('tempo_s', 'frequencia_FP_relativa_MHz',
          'detuning_FP_relativo_MHz', 'OD_longitudinal', 'OD_transversal')
MAX_CSV_BYTES = 80 * 1024 * 1024


# Conjunto portátil de dados calibrados, OD e metadados de origem.
@dataclass
class DatasetImportado:
    nome: str
    tempo_s: np.ndarray
    frequencia_fp_mhz: np.ndarray
    detuning_mhz: np.ndarray
    od_longitudinal: np.ndarray
    od_transversal: np.ndarray
    origem: str = ''
    sentido_modulacao: str = 'desconhecido'
    arquivo_run: str = ''
    heat_pulse_duration_ms: float | None = None
    heat_pulse_voltage_V: float | None = None


# Gera nome de CSV com identificador, nome sanitizado e sentido de varredura.
def filename_for_group(group):
    safe = re.sub(r'[^\w-]+', '_', str(group['nome']), flags=re.UNICODE).strip('_')[:65]
    return f"{int(group['id']):03d}_{safe or 'conjunto'}_{group.get('sentido_modulacao', 'desconhecido')}.csv"


# Empacota um conjunto já calibrado para armazenamento ou exportação.
def from_calibrated(group, dat, reference_mhz, direction):
    return DatasetImportado(
        nome=str(group['nome']), tempo_s=np.asarray(dat.tempo_s),
        frequencia_fp_mhz=np.asarray(dat.frequencia_mhz),
        detuning_mhz=np.asarray(dat.detuning(reference_mhz, sinal=direction)),
        od_longitudinal=np.asarray(dat.od_longitudinal),
        od_transversal=np.asarray(dat.od_transversal),
        sentido_modulacao=group.get('sentido_modulacao', 'desconhecido'))


# Verifica tamanhos, detuning e quantidade de amostras válidas antes de serializar.
def _validate(dataset):
    fields = [getattr(dataset, k) for k in ('tempo_s', 'frequencia_fp_mhz',
                                           'detuning_mhz', 'od_longitudinal', 'od_transversal')]
    fields = [np.asarray(v, dtype=float).ravel() for v in fields]
    n = len(fields[0])
    if n < 20 or any(len(arr) != n for arr in fields):
        raise ValueError('Conjunto necessita de pelo menos 20 amostras e colunas de igual tamanho.')
    if not np.isfinite(fields[2]).all() or np.ptp(fields[2]) < 10:
        raise ValueError('Detuning inválido ou excursão menor que 10 MHz.')
    if not np.all(np.diff(np.sort(fields[2])) > 0):
        raise ValueError('Detuning com valores duplicados (não monotônico para o fit).')
    if not (np.isfinite(fields[3]).sum() >= 20 or np.isfinite(fields[4]).sum() >= 20):
        raise ValueError('O conjunto não possui 20 pontos válidos em nenhum canal de OD.')
    return fields


# Serializa os vetores e metadados nas colunas CSV padronizadas.
def to_csv(dataset):
    cols = _validate(dataset)
    output = io.StringIO(newline='')
    writer = csv.writer(output)
    writer.writerow((*FIELDS, 'sentido_modulacao', 'arquivo_run', 'heat_pulse_duration_ms', 'heat_pulse_voltage_V'))
    writer.writerows((*row, dataset.sentido_modulacao, dataset.arquivo_run, dataset.heat_pulse_duration_ms, dataset.heat_pulse_voltage_V) for row in zip(*cols))
    return output.getvalue()


# Lê e valida CSV exportado, preservando o detuning e a origem experimental.
def parse_csv(content, name='conjunto.csv'):
    if isinstance(content, bytes):
        if len(content) > MAX_CSV_BYTES:
            raise ValueError('CSV acima do limite de 80 MB.')
        content = content.decode('utf-8-sig')
    elif len(content.encode('utf-8')) > MAX_CSV_BYTES:
        raise ValueError('CSV acima do limite de 80 MB.')
    rd = csv.DictReader(io.StringIO(content))
    if not rd.fieldnames:
        raise ValueError('Arquivo CSV vazio.')
    cols = set(rd.fieldnames)
    if not set(FIELDS).issubset(cols):
        raise ValueError('Colunas obrigatórias: ' + ', '.join(FIELDS))
    arrs = {k: [] for k in FIELDS}
    sentidos = set()
    meta = {k: set() for k in ('arquivo_run', 'heat_pulse_duration_ms', 'heat_pulse_voltage_V')}
    for line in rd:
        for k in meta:
            meta[k].add((line.get(k) or '').strip())
        sentidos.add((line.get('sentido_modulacao') or 'desconhecido').strip())
        for k in FIELDS:
            value = (line.get(k) or '').strip()
            if not value:
                arrs[k].append(float('nan'))
            else:
                arrs[k].append(float(value))
    ds = DatasetImportado(
        nome=Path(name).stem, tempo_s=np.asarray(arrs[FIELDS[0]]),
        frequencia_fp_mhz=np.asarray(arrs[FIELDS[1]]),
        detuning_mhz=np.asarray(arrs[FIELDS[2]]),
        od_longitudinal=np.asarray(arrs[FIELDS[3]]),
        od_transversal=np.asarray(arrs[FIELDS[4]]), origem=name,
        sentido_modulacao=next(iter(sentidos)) if len(sentidos)==1 and sentidos <= {'subida', 'descida'} else 'desconhecido')
    for k, vals in meta.items():
        if len(vals) > 1:
            raise ValueError(f'Metadados inconsistentes: {k}')
        v = next(iter(vals), '')
        if k == 'arquivo_run':
            ds.arquivo_run = v
        elif v:
            num = float(v)
            setattr(ds, k, num if np.isfinite(num) else None)
    _validate(ds)
    return ds


def export_zip(path, entries, metadata):
    """entries: lista de (nome_arquivo_csv, DatasetImportado); ZIP sem extrair nada."""
    if not entries:
        raise ValueError('Não há conjuntos para exportar.')
    manifest = {'formato': 'yb-studio-conjuntos-v1', 'metadados': metadata,
                'conjuntos': [{'arquivo': file, 'nome': data.nome}
                              for file, data in entries]}
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for filename, data in entries:
            archive.writestr(filename, to_csv(data))
        archive.writestr('manifesto.json', json.dumps(manifest, ensure_ascii=False, indent=2))


def import_zip(path):
    """Lê diretamente CSVs dentro do ZIP, sem extrair arquivos no disco."""
    result = []
    with zipfile.ZipFile(path, 'r') as zf:
        names = [entry for entry in zf.infolist()
                 if not entry.is_dir() and entry.filename.lower().endswith('.csv')]
        if not names:
            raise ValueError('O ZIP não contém conjuntos CSV.')
        if len(names) > 500:
            raise ValueError('ZIP contém conjuntos demais (máximo 500).')
        metadata = {}
        if 'manifesto.json' in zf.namelist():
            item = zf.getinfo('manifesto.json')
            if item.file_size < 1024 * 1024:
                metadata = json.loads(zf.read(item).decode('utf-8-sig'))
        aliases = {e.get('arquivo'): e.get('nome') for e in metadata.get('conjuntos', [])}
        for entry in names:
            if entry.file_size > MAX_CSV_BYTES:
                raise ValueError(f'{entry.filename}: arquivo maior que 80 MB.')
            ds = parse_csv(zf.read(entry), Path(entry.filename).name)
            if entry.filename in aliases and aliases[entry.filename]:
                ds.nome = str(aliases[entry.filename])
            ds.origem = str(path) + '::' + entry.filename
            run = metadata.get('metadados', {}).get('arquivo_RUN')
            manifest_run = Path(run.replace('\\', '/')).stem if isinstance(run, str) and run else ''
            compatible = not ds.arquivo_run or (manifest_run and ds.arquivo_run == manifest_run)
            if not ds.arquivo_run:
                ds.arquivo_run = manifest_run
            for k in ('heat_pulse_duration_ms', 'heat_pulse_voltage_V'):
                if compatible and getattr(ds, k) is None:
                    value = metadata.get('metadados', {}).get(k)
                    if value is not None:
                        num = float(value)
                        setattr(ds, k, num if np.isfinite(num) else None)
            result.append(ds)
    return result


# ============================================================================
# Exportação de gráficos experimentais
# ============================================================================

# Exportação analítica da aquisição e da calibração global, sem depender de Qt.


# Formata informações da calibração para identificação do gráfico exportado.
def calibration_label(result):
    if result is None:
        return 'Calibração ainda não realizada.'
    m = result['mod'].best_values
    p = result['fp'].best_values
    # Formata valores da calibração para o relatório.
    def n(key, fmt='.4g'):
        v = result.get(key, float('nan'))
        return format(v, fmt) if np.isfinite(v) else '—'
    return (f"Modulação ajustada: {m['f']:.4f} Hz | ganho: {m['gain']:.4f} V | offset: {m['off']:.4f} V\n"
            f"FSR de referência: {n('fsr_mhz')} MHz | FSR por rampa: {n('n_fsrs_ramp')} | FSR em tensão: {n('period_v')} V\n"
            f"r efetivo: {p['r']:.4f} | finesse: {n('finesse')} | fator: {n('factor')} MHz/V | sweep estimado: {n('sweep_mhz')} MHz\n"
            f"R² FP: {n('r2_main')} | R² modulação: {result['mod'].r2:.4f} | RMS: {n('rms_mhz')} MHz | rampas ↑/↓: {result.get('avg_n_up', '—')}/{result.get('avg_n_down', '—')}")


# Cria a figura de dados brutos, seleção temporal e calibração para exportação.
def export_raw_image(path, t, data, bounds, result=None, *, source, heat=None):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    t, data = np.asarray(t), np.asarray(data)
    i0, i1 = map(int, bounds)
    if data.ndim != 2 or data.shape[0] != len(t) or data.shape[1] < 6 or not 0 <= i0 < i1 <= len(t):
        raise ValueError('Dados ou região inválidos para exportação.')
    s = slice(i0, i1)
    tm = t*1000
    if result is not None:
        for k in ('fp_curve', 'mod_curve', 'freq'):
            if np.shape(result[k]) != t.shape:
                raise ValueError('Calibração não corresponde à RUN atual.')
    # Exportação enxuta: somente os quatro canais no tempo, completos e na seleção.
    rows = 4
    fig = Figure(figsize=(12, 3.0*rows+2.4), facecolor='white', layout='constrained')
    FigureCanvasAgg(fig)
    axs = fig.subplots(rows, 2, squeeze=False)
    for j, (col, name, color) in enumerate([(0,'APD longitudinal','#946200'), (2,'APD transversal','#a52670'), (1,'Fabry–Perot','#16788b'), (5,'Modulação','#28804a')]):
        for row, sel, suffix in ((j//2, slice(None), 'RUN inteira'), (2+j//2, s, 'região selecionada')):
            ax = axs[row, j%2]
            ax.plot(tm[sel], data[sel,col], color=color, lw=.8, label='Dados')
            if row < 2:
                ax.axvspan(tm[i0], tm[i1-1], color='#7890a8', alpha=.18, label='Seleção')
            if result is not None and col in (1,5):
                ax.plot(tm[sel], result['fp_curve' if col==1 else 'mod_curve'][sel], color='#c5232e', lw=.9, label='Fit global')
            ax.set(title=f'{name} — {suffix}', xlabel='Tempo (ms)', ylabel='Tensão (V)')
            ax.grid(alpha=.18); ax.legend(fontsize=8)
    quality = textwrap.fill(str(result.get('quality','')), width=100) if result is not None else ''
    fig.suptitle(f'{source}\n{heat_label(heat or {})}\n{calibration_label(result)}\nSeleção APD: {tm[i0]:.4f}–{tm[i1-1]:.4f} ms. Calibração: RUN inteira.\n{quality}', fontsize=11)
    fig.savefig(Path(path), dpi=300, format='png')
    fig.clear()


# ============================================================================
# Exportação de resultados espectroscópicos
# ============================================================================

# Relatório PNG de um fit de OD, independente da interface Qt.


# Remove caracteres inadequados para nomes de arquivos.
def safe_filename(value):
    return re.sub(r'[^\w.-]+', '_', str(value), flags=re.UNICODE).strip('._')[:100] or 'conjunto'


# Gera nome de PNG com origem, conjunto e perfil de linha.
def fit_image_filename(source, group, profile):
    return f'{safe_filename(source)}_{safe_filename(group)}_fit_{safe_filename(profile)}.png'


# Formata valores numéricos, mostrando traço quando ausentes ou não finitos.
def _format_report_number(value, fmt='.5g'):
    try:
        value = float(value)
        return format(value, fmt) if np.isfinite(value) else '—'
    except (TypeError, ValueError):
        return '—'


def export_fit_image(path, x, y_long, y_trans, result, *, source, group,
                     direction='desconhecido', mirrored=False, heat=None):
    """Grava os dados e o resultado efetivamente calculado (não a prévia)."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    x, yl, yt, fl, ft = [np.asarray(a, dtype=float) for a in
        (x, y_long, y_trans, result.curva_longitudinal, result.curva_transversal)]
    if x.ndim != 1 or not len(x) or any(a.shape != x.shape for a in (yl, yt, fl, ft)):
        raise ValueError('Vetores incompatíveis para exportar a imagem.')
    p = result.params
    peaks = p.get('picos_transversais', [])
    profile = p.get('perfil', 'gaussiana')
    channels = []
    if result.used_longitudinal:
        channels.append(('Longitudinal', yl, fl, '#946200', result.r2_longitudinal))
    if result.used_transversal:
        channels.append(('Transversal', yt, ft, '#a52670', result.r2_transversal))
    if not channels:
        raise ValueError('Nenhum canal ajustado para exportar.')
    if peaks:
        columns = ['Pico', 'Centro (MHz)', 'σ (MHz)', 'γ (MHz)', 'T eq. (K)', 'Amplitude']
        rows = [[str(c['pico']), _format_report_number(c['centro_mhz'], '+.3f'),
                 _format_report_number(c['sigma_mhz'], '.3f'), _format_report_number(c['gamma_mhz'], '.3f'),
                 _format_report_number(c['temperatura_equivalente_k'], '.4f'), _format_report_number(c['amplitude'])]
                for c in peaks]
        details = f"Offset transversal C = {_format_report_number(p.get('C_trans'))}  |  R² = {_format_report_number(result.r2_transversal, '.5f')}\nCentros livres; sem parâmetro de deslocamento Doppler médio."
    else:
        columns = ['Parâmetro'] + [c[0] for c in channels]
        specifications = [('σ gaussiano (MHz)', 'sigma_long_mhz', 'sigma_trans_mhz'),
                          ('T Doppler equivalente (K)', 'T_long_K', 'T_trans_K'),
                          ('Δν Doppler (MHz)', 'delta_omega_mhz', 'delta_omega_trans_mhz'),
                          ('Velocidade (m/s)', 'v_cm_m_s', 'v_trans_m_s'),
                          ('Amplitude A', 'A_long', 'A_trans'),
                          ('Offset C', 'C_long', 'C_trans')]
        if profile == 'voigt':
            specifications.insert(1, ('γ lorentziano fixo (MHz)', 'gamma_long_mhz', 'gamma_trans_mhz'))
        rows = [[label] + [_format_report_number(p.get(lk if c[0] == 'Longitudinal' else tk)) for c in channels]
                for label, lk, tk in specifications]
        rows.append(['R²'] + [_format_report_number(c[4], '.5f') for c in channels])
        details = f"ν₀ = {_format_report_number(p.get('nu0_mhz'), '+.3f')} MHz"
        if result.used_longitudinal:
            details += '  |  Longitudinal: ± Doppler'
        if result.used_transversal:
            details += '  |  Transversal: ΔνD = 0 (fixo)'
        details += '  |  Modelo espelhado' if mirrored else ''
    if profile == 'voigt':
        details += '\nFWHM lorentziana fixa = 29,13 MHz (γ = 14,565 MHz)'
    alerts = str(result.alerta or '').strip()
    if any(not np.isfinite(c[4]) or c[4] < .80 for c in channels):
        alerts = (alerts + '; ' if alerts else '') + 'R² baixo ou indisponível'
    warning = textwrap.fill('Avisos: ' + (alerts or 'nenhum aviso automático'), width=108)
    foot = warning + '\nTemperaturas equivalentes: pressupõem alargamento gaussiano Doppler.'
    # Altura cresce com número de picos; evita cortar linhas da tabela ou avisos.
    table_height = .32 * (len(rows) + 1) + 1.0
    footer_height = .22 * len(foot.splitlines()) + .35
    plot_height = 2.5 * len(channels)
    title = textwrap.fill(f'{source} — {group}', width=85) + '\n' + heat_label(heat or {})
    extra_title = .20 * (len(title.splitlines()) - 1)
    height = 1.30 + extra_title + plot_height + table_height + footer_height
    fig = Figure(figsize=(10.5, height), dpi=300, facecolor='white')
    FigureCanvasAgg(fig)
    fig.text(.07, 1-.26/height, 'Yb · Ajuste espectral de densidade óptica', fontsize=16,
             weight='bold', va='top', color='#172334')
    fig.text(.07, 1-.62/height, title, fontsize=11, weight='bold', va='top')
    subtitle = (f'{profile.capitalize()} · {"Picos livres" if peaks else "Modelo isotópico/hiperfino"} · '
                f'Modulação: {direction} · {"Convergiu" if result.success else "Não convergiu"} '
                f'({result.nfev} avaliações)')
    fig.text(.07, 1-(1.02+extra_title)/height, subtitle, fontsize=9.5, va='top', color='#405169')
    gs = fig.add_gridspec(len(channels)+1, 1, left=.10, right=.96,
                         top=1-(1.43+extra_title)/height, bottom=footer_height/height,
                         height_ratios=[2.5]*len(channels)+[table_height], hspace=.38)
    first = None
    for i, (label, observed, fitted, color, r2) in enumerate(channels):
        ax = fig.add_subplot(gs[i], sharex=first)
        if first is None:
            first = ax
        ax.plot(x, observed, color=color, lw=.9, alpha=.84, label='OD experimental')
        if peaks and label == 'Transversal':
            for j, c in enumerate(peaks):
                curve = float(p['C_trans']) + c['amplitude'] * perfil_unitario(
                    x, c['centro_mhz'], c['sigma_mhz'], perfil=c.get('perfil', profile),
                    gamma_mhz=c['gamma_mhz'])
                ax.plot(x, curve, color='#658b79', lw=.9, ls='--', alpha=.75,
                        label='Componentes + C' if j == 0 else '_nolegend_')
        ax.plot(x, fitted, color='#c5232e', lw=1.7, label='Fit')
        ax.set_title(f'{label}  ·  R² = {_format_report_number(r2, ".5f")}', loc='left', fontsize=11, weight='bold')
        ax.set_ylabel('OD')
        ax.grid(alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend(loc='best', fontsize=8, frameon=False)
        if i == len(channels)-1:
            ax.set_xlabel('Detuning relativo ao FP (MHz)')
        else:
            ax.tick_params(labelbottom=False)
    ax = fig.add_subplot(gs[-1])
    ax.set_axis_off()
    ax.text(0, 1, 'Parâmetros do ajuste', transform=ax.transAxes, fontsize=12, weight='bold', va='top')
    ax.text(0, .90, details, transform=ax.transAxes, fontsize=9, va='top')
    table = ax.table(cellText=rows, colLabels=columns, cellLoc='center',
                     colWidths=([.40]+[.60/len(channels)]*len(channels) if not peaks else None),
                     bbox=[0, 0, 1, .72])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor('#d6dee7')
        cell.set_linewidth(.5)
        cell.set_facecolor('#e6edf5' if row == 0 else ('#f6f8fb' if row % 2 else 'white'))
        if row == 0:
            cell.set_text_props(weight='bold')
        elif col == 0 and not peaks:
            cell.set_text_props(ha='left')
    fig.text(.07, .20/height, foot, fontsize=8.5, va='bottom', color='#405169')
    fig.savefig(Path(path), dpi=300, format='png', facecolor='white')
    fig.clear()
