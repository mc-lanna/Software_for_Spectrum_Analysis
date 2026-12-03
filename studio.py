"""Interface gráfica do Yb Studio: páginas, navegação e ponto de entrada.

Versão 0.2 compacta: seções comentadas em português; cálculos preservados.
"""
from __future__ import annotations

# Biblioteca padrão: caminhos, arquivos, expressões regulares e argumentos.
import csv
import json
import re
import sys
import zipfile
from pathlib import Path

# Dependências gráficas e numéricas.
import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

# Modelo físico e otimização espectroscópica (sem dependência da interface).
from physics import (
    LAMBDA_NM, LINHAS, modelo_transversal, modelo_longitudinal,
    componentes_transversais,
    temperatura_de_sigma, sigma_mhz, velocidade_de_deslocamento,
    deslocamento_doppler_mhz, Palpites, sobreposicao_manual,
    ajustar_espectros, ajustar_picos_transversais, perfil_unitario,
)
# Processamento da aquisição experimental.
from processing import (
    FSR_MHZ, fit_fp_and_mod, fit_fp_average_all, baseline_superior,
    baseline_pontos, normalize_last_period, estimate_apd_frequency,
    estimate_mod_frequency, NORMALIZATION_METHODS, densidade_optica,
    extrair_conjunto, media_conjuntos, sentido_modulacao,
)
# Persistência, metadados e relatórios. O alias distingue os dois leitores RUN.
from data_io import (
    parse_csv, import_zip, heat_label, export_fit_image, fit_image_filename,
    load_run as load_matrix_run, key, from_calibrated, to_csv,
    filename_for_group, export_zip, heat_metadata, export_raw_image,
    calibration_label,
)


# ============================================================================
# Página de simulação independente
# ============================================================================

# Simulacao independente de RUN para a linha de 398,7998 nm do Yb.
#
# Interface didatica, compacta e sem area de rolagem. A temperatura e a
# velocidade do centro de massa sao as entradas fisicas; sigma e o deslocamento
# Doppler sao grandezas calculadas e mantidas como atributos ocultos para
# compatibilidade com FitYbTab (copiar valores da simulação).
#
# Modelo: fornecido por physics.py, SEM alteracao dos pesos,
# shifts isotopicos ou da soma co+contrapropagante.


# Obtém a enumeração de orientação compatível com Qt 5 e Qt 6.
def _orientation(name):
    enum = getattr(QtCore.Qt, "Orientation", QtCore.Qt)
    return getattr(enum, name)


# Obtém a opção de alinhamento central nas versões suportadas do Qt.
def _align_center():
    enum = getattr(QtCore.Qt, "AlignmentFlag", QtCore.Qt)
    return getattr(enum, "AlignCenter")


class SimulacaoYbTab(QtWidgets.QWidget):
    """Laboratorio teorico aberto mesmo sem uma aquisicao experimental."""

    # Cria os controles de temperatura, velocidade e referência e conecta os gráficos.
    def __init__(self, parent=None):
        super().__init__(parent)
        self.nu = np.linspace(-16000.0, 16000.0, 36000)
        self._busy = False
        self.setObjectName("simulationPage")

        # Valor padrao corresponde ao sigma = 45 MHz do projeto original.
        self.default_temperature = float(temperatura_de_sigma(45.0))
        self.default_velocity = float(velocidade_de_deslocamento(250.0))

        # Atributos usados por FitYbTab. Nao aparecem como controles na UI.
        self.sigma_t = self._hidden_value(0.01, 5000.0, 45.0)
        self.sigma_l = self._hidden_value(0.01, 5000.0, 45.0)
        self.dw_l = self._hidden_value(0.0, 3000.0, 250.0)
        self.amplitude_t = self._hidden_value(1.0, 1.0, 1.0)

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        heading = QtWidgets.QHBoxLayout()
        root.addLayout(heading)
        text = QtWidgets.QVBoxLayout()
        title = QtWidgets.QLabel("SIMULADOR DE ESPECTROS · ITÉRBIO")
        title.setObjectName("pageTitle")
        text.addWidget(title)
        subtitle = QtWidgets.QLabel(
            "Experimente variar a temperatura e o movimento dos átomos. "
            "Nenhum arquivo experimental é necessário.")
        subtitle.setObjectName("pageSubtitle")
        subtitle.setWordWrap(True)
        text.addWidget(subtitle)
        heading.addLayout(text, 1)
        self.btn_reset = QtWidgets.QPushButton("Restaurar valores")
        self.btn_reset.clicked.connect(self.reset_parameters)
        heading.addWidget(self.btn_reset)

        splitter = QtWidgets.QSplitter(_orientation("Horizontal"))
        splitter.setChildrenCollapsible(False)
        root.addWidget(splitter, 1)

        # ------ Coluna lateral: apenas as grandezas compreensíveis -------
        side = QtWidgets.QFrame()
        side.setObjectName("simSide")
        side.setMinimumWidth(270)
        sidebar = QtWidgets.QVBoxLayout(side)
        sidebar.setContentsMargins(13, 12, 13, 12)
        sidebar.setSpacing(10)
        side_scroll = QtWidgets.QScrollArea()
        side_scroll.setWidgetResizable(True)
        side_scroll.setMinimumWidth(300)
        side_scroll.setMaximumWidth(460)
        side_scroll.setWidget(side)
        sidebar.setSizeConstraint(QtWidgets.QLayout.SizeConstraint.SetMinimumSize if hasattr(QtWidgets.QLayout, "SizeConstraint") else QtWidgets.QLayout.SetMinimumSize)
        splitter.addWidget(side_scroll)

        reference_box = QtWidgets.QGroupBox("Referência espectral")
        sidebar.addWidget(reference_box)
        ref_layout = QtWidgets.QFormLayout(reference_box)
        ref_layout.setSpacing(7)
        ref_layout.setRowWrapPolicy(QtWidgets.QFormLayout.RowWrapPolicy.WrapAllRows if hasattr(QtWidgets.QFormLayout, "RowWrapPolicy") else QtWidgets.QFormLayout.WrapAllRows)
        self.nu0_global = self._spin(-3000.0, 3000.0, 0.0, 10.0, 2, "MHz")
        self.nu0_global.setToolTip(
            "Desloca o ¹⁷⁴Yb e todas as demais transições juntos. "
            "Não altera seus deslocamentos isotópicos relativos.")
        ref_layout.addRow("Shift do ¹⁷⁴Yb", self.nu0_global)

        trans_box = QtWidgets.QGroupBox("Laser transversal")
        sidebar.addWidget(trans_box)
        trans_layout = QtWidgets.QFormLayout(trans_box)
        trans_layout.setSpacing(7)
        trans_layout.setRowWrapPolicy(QtWidgets.QFormLayout.RowWrapPolicy.WrapAllRows if hasattr(QtWidgets.QFormLayout, "RowWrapPolicy") else QtWidgets.QFormLayout.WrapAllRows)
        self.temperature_t = self._spin(
            0.01, 15000.0, self.default_temperature, 0.5, 4, "K")
        self.temperature_t.setToolTip(
            "Temperatura gaussiana equivalente à dispersão de velocidades "
            "na direção do feixe transversal.")
        trans_layout.addRow("Temperatura", self._with_slider(self.temperature_t, "temperature"))
        self.info_t = QtWidgets.QLabel()
        self.info_t.setObjectName("simDerived")
        self.info_t.setWordWrap(True)
        trans_layout.addRow(self.info_t)

        long_box = QtWidgets.QGroupBox("Laser longitudinal")
        sidebar.addWidget(long_box)
        long_layout = QtWidgets.QFormLayout(long_box)
        long_layout.setSpacing(7)
        long_layout.setRowWrapPolicy(QtWidgets.QFormLayout.RowWrapPolicy.WrapAllRows if hasattr(QtWidgets.QFormLayout, "RowWrapPolicy") else QtWidgets.QFormLayout.WrapAllRows)
        self.temperature_l = self._spin(
            0.01, 15000.0, self.default_temperature, 0.5, 4, "K")
        long_layout.addRow("Temperatura", self._with_slider(self.temperature_l, "temperature"))
        max_velocity = velocidade_de_deslocamento(2500.0)
        self.velocity_l = self._spin(
            0.0, max_velocity, self.default_velocity, 5.0, 3, "m/s")
        self.velocity_l.setToolTip(
            "Módulo da velocidade do centro de massa. "
            "O modelo simétrico co/contra não identifica o sentido do movimento.")
        long_layout.addRow("Velocidade |vCM|", self._with_slider(self.velocity_l, "velocity"))
        self.info_l = QtWidgets.QLabel()
        self.info_l.setObjectName("simDerived")
        self.info_l.setWordWrap(True)
        long_layout.addRow(self.info_l)

        self.btn_table = QtWidgets.QPushButton("Ver transições e pesos")
        self.btn_table.clicked.connect(self.show_lines_table)
        sidebar.addWidget(self.btn_table)

        sidebar.addStretch(1)
        sidebar.addWidget(QtWidgets.QLabel(f"λ = {LAMBDA_NM:.4f} nm  ·  174 u"))

        # ------- Área principal: grandes gráficos, sem rolagem -------
        graphs = QtWidgets.QSplitter(_orientation("Vertical"))
        graphs.setChildrenCollapsible(False)
        splitter.addWidget(graphs)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([330, 950])

        self.plot_t = pg.PlotWidget(title="Transversal · perfil de absorção")
        self.plot_l = pg.PlotWidget(title="Longitudinal · co + contrapropagante")
        graphs.addWidget(self.plot_t)
        graphs.addWidget(self.plot_l)
        graphs.setStretchFactor(0, 1)
        graphs.setStretchFactor(1, 1)

        self._config_plot(self.plot_t)
        self._config_plot(self.plot_l)
        self.plot_t.addLegend(offset=(-12, 10))
        self.plot_l.addLegend(offset=(-12, 10))
        colors = ("#F28EAE", "#C3A6FF", "#F7D774", "#A4B8FF", "#76D9AD",
                  "#DF9BE8", "#65C7E8", "#9BDDF1", "#FFA971", "#B2BDC8")
        self.curves_t_components = []
        self.curves_l_plus = []
        self.curves_l_minus = []
        for line, color in zip(LINHAS, colors):
            pen = pg.mkPen(color, width=1.3)
            self.curves_t_components.append(self.plot_t.plot(pen=pen))
            self.curves_l_plus.append(self.plot_l.plot(pen=pen))
            self.curves_l_minus.append(self.plot_l.plot(pen=pen))
        self.curve_t = self.plot_t.plot(pen=pg.mkPen("#FFFFFF", width=2.5), name="Soma total")
        self.curve_l = self.plot_l.plot(pen=pg.mkPen("#FFFFFF", width=2.5), name="Soma total")
        self.curve_t.setZValue(10)
        self.curve_l.setZValue(10)
        visibility_box = QtWidgets.QGroupBox("Curvas visíveis · ambos os gráficos")
        visible_grid = QtWidgets.QGridLayout(visibility_box)
        total_check = QtWidgets.QCheckBox("Soma total")
        total_check.setChecked(True)
        total_check.toggled.connect(self.curve_t.setVisible)
        total_check.toggled.connect(self.curve_l.setVisible)
        visible_grid.addWidget(total_check, 0, 0, 1, 2)
        for i, (line, color, ct, cp, cm) in enumerate(zip(
                LINHAS, colors, self.curves_t_components, self.curves_l_plus, self.curves_l_minus)):
            check = QtWidgets.QCheckBox(line.rotulo)
            check.setStyleSheet(f"QCheckBox {{color: {color};}}")
            check.setChecked(True)
            check.toggled.connect(ct.setVisible)
            check.toggled.connect(cp.setVisible)
            check.toggled.connect(cm.setVisible)
            visible_grid.addWidget(check, i + 1, 0, 1, 2)
        sidebar.insertWidget(sidebar.count()-2, visibility_box)
        self.ref_t = pg.InfiniteLine(pos=0, angle=90,
                                     pen=pg.mkPen("#7988A8", width=1.3))
        self.ref_l = pg.InfiniteLine(pos=0, angle=90,
                                     pen=pg.mkPen("#7988A8", width=1.3))
        self.plot_t.addItem(self.ref_t, ignoreBounds=True)
        self.plot_l.addItem(self.ref_l, ignoreBounds=True)

        self.footnote = QtWidgets.QLabel(
            "Modelo gaussiano · Intensidades relativas fixas · Branco = soma; cores = transições · "
            "T e |vCM| são grandezas equivalentes do modelo, não medições.")
        self.footnote.setWordWrap(True)
        self.footnote.setObjectName("pageSubtitle")
        root.addWidget(self.footnote)

        self.temperature_t.valueChanged.connect(self.refresh_transverse)
        self.temperature_l.valueChanged.connect(self.refresh_longitudinal)
        self.velocity_l.valueChanged.connect(self.refresh_longitudinal)
        self.nu0_global.valueChanged.connect(self.refresh)
        self.refresh()

    # YB_SIM_SLIDERS_V1: controles fisicos com slider, sem setas.
    def _with_slider(self, spin, quantity):
        """Barra logaritmica para T e quadratica para |vCM|.

        O QDoubleSpinBox permanece para digitacao precisa, mas sem setas.
        Atributos ocultos sigma_t/sigma_l/dw_l continuam acessiveis pelo fit.
        """
        import math
        horizontal = (QtCore.Qt.Orientation.Horizontal
                      if hasattr(QtCore.Qt, 'Orientation') else QtCore.Qt.Horizontal)
        no_buttons = (QtWidgets.QAbstractSpinBox.ButtonSymbols.NoButtons
                      if hasattr(QtWidgets.QAbstractSpinBox, 'ButtonSymbols')
                      else QtWidgets.QAbstractSpinBox.NoButtons)
        spin.setButtonSymbols(no_buttons)
        spin.setProperty('yb_slider_only', True)

        holder = QtWidgets.QWidget()
        column = QtWidgets.QVBoxLayout(holder)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(3)
        column.addWidget(spin)
        bar = QtWidgets.QSlider(horizontal)
        bar.setRange(0, 1000)
        bar.setFixedHeight(19)
        bar.setToolTip('Arraste para variar o parametro. Digite no campo acima para maior precisao.')
        bar.setStyleSheet("""
            QSlider::groove:horizontal {height: 5px; background: #34485D; border-radius: 2px;}
            QSlider::sub-page:horizontal {background: #4FC2E7; border-radius: 2px;}
            QSlider::handle:horizontal {width: 14px; margin: -6px 0;
                border-radius: 7px; background: #B4EBFF; border: 1px solid #449ABB;}
            QSlider::handle:horizontal:hover {background: white;}
        """)
        column.addWidget(bar)
        holder.setMinimumHeight(spin.minimumHeight() + bar.height() + column.spacing())
        hi = float(spin.maximum())
        lo = max(float(spin.minimum()), 1e-5)
        if quantity == 'temperature':
            lowlog, widthlog = math.log(lo), math.log(hi / lo)
            # Mapeia a posição discreta da barra para a grandeza física.
            def as_value(pos):
                return math.exp(lowlog + widthlog * pos / 1000.0)
            # Mapeia a grandeza física para a posição discreta da barra.
            def as_position(value):
                return round(1000.0 * math.log(max(lo, value) / lo) / widthlog)
        elif quantity == 'signed_velocity':
            # Mapeia a posição discreta da barra para a grandeza física.
            def as_value(pos):
                return hi * (2 * pos / 1000.0 - 1)
            # Mapeia a grandeza física para a posição discreta da barra.
            def as_position(value):
                return round(500.0 * (float(value) / hi + 1))
        else:
            # Mapeia a posição discreta da barra para a grandeza física.
            def as_value(pos):
                return hi * (pos / 1000.0) ** 2
            # Mapeia a grandeza física para a posição discreta da barra.
            def as_position(value):
                return round(1000.0 * math.sqrt(max(0., value) / hi))

        # Sincroniza o campo numérico a partir da posição da barra.
        def from_bar(pos):
            spin.setValue(as_value(pos))

        # Sincroniza a posição da barra a partir do valor digitado.
        def from_spin(value):
            bar.blockSignals(True)
            try:
                bar.setValue(max(0, min(1000, as_position(value))))
            finally:
                bar.blockSignals(False)

        bar.valueChanged.connect(from_bar)
        spin.valueChanged.connect(from_spin)
        spin._yb_slider = bar
        spin._yb_sync_slider = from_spin
        from_spin(spin.value())
        return holder

    def _hidden_value(self, minimum, maximum, start):
        """Compatibilidade da aba Fit OD (consulta .value())."""
        control = QtWidgets.QDoubleSpinBox(self)
        control.setRange(minimum, maximum)
        control.setDecimals(6)
        control.setValue(start)
        control.hide()
        return control

    # Configura um campo de entrada numérica com limites, passo e unidades.
    @staticmethod
    def _spin(lo, hi, initial, step, decimals, suffix):
        w = QtWidgets.QDoubleSpinBox()
        w.setRange(float(lo), float(hi))
        w.setDecimals(decimals)
        w.setSingleStep(float(step))
        w.setKeyboardTracking(False)
        w.setSuffix(" " + suffix)
        w.setValue(initial)
        w.setMinimumWidth(145)
        w.setMinimumHeight(38)
        return w

    # Define eixos, grade e opções visuais dos gráficos da simulação.
    @staticmethod
    def _config_plot(widget):
        plot = widget.getPlotItem()
        plot.setLabel("left", "Amplitude relativa", units="u.a.")
        plot.setLabel("bottom", "Detuning relativo ao ¹⁷⁴Yb", units="MHz")
        plot.getAxis("bottom").enableAutoSIPrefix(False)
        plot.showGrid(x=True, y=True, alpha=.16)
        plot.setXRange(-1350, 2750, padding=0.02)
        plot.setYRange(-0.05, 1.8, padding=0.02)

    # Atualiza ambos os canais após alteração da referência comum.
    def refresh(self, *args):
        self.ref_t.setPos(self.nu0_global.value())
        self.ref_l.setPos(self.nu0_global.value())
        self.refresh_transverse()
        self.refresh_longitudinal()

    # Converte T em sigma e recalcula o espectro transversal.
    def refresh_transverse(self, *args):
        t = self.temperature_t.value()
        sigma = float(sigma_mhz(t))
        self.sigma_t.setValue(sigma)
        y = modelo_transversal(
            self.nu, sigma_mhz_val=sigma, nu0_mhz=self.nu0_global.value(),
            amplitude=1.0, offset=0.0)
        for curve, component in zip(self.curves_t_components, componentes_transversais(self.nu, sigma, self.nu0_global.value())):
            curve.setData(self.nu, component)
        self.curve_t.setData(self.nu, y)
        self.info_t.setText(f"σ = {sigma:.2f} MHz  ·  ΔνD,trans = 0 MHz (fixo)  ·  A = 1")
        self._update_y(self.plot_t, y)
        self._update_x(self.plot_t, sigma, 0.0)

    # Converte T e velocidade em sigma e Doppler e recalcula a soma co/contra.
    def refresh_longitudinal(self, *args):
        t = self.temperature_l.value()
        speed = self.velocity_l.value()
        sigma = float(sigma_mhz(t))
        dw = float(deslocamento_doppler_mhz(speed))
        self.sigma_l.setValue(sigma)
        self.dw_l.setValue(dw)
        ref = self.nu0_global.value()
        y = modelo_longitudinal(
            self.nu, sigma_mhz_val=sigma, nu0_mhz=ref,
            delta_omega_mhz=dw, amplitude=1.0, offset=0.0)
        for cp, cm, line in zip(self.curves_l_plus, self.curves_l_minus, LINHAS):
            center = ref + line.deslocamento_mhz
            cp.setData(self.nu, line.amplitude * perfil_unitario(self.nu, center + dw, sigma))
            cm.setData(self.nu, line.amplitude * perfil_unitario(self.nu, center - dw, sigma))
        self.curve_l.setData(self.nu, y)
        self.info_l.setText(
            f"σ = {sigma:.2f} MHz  ·  ΔνD = ±{dw:.2f} MHz  ·  A = 1")
        self._update_y(self.plot_l, y)
        self._update_x(self.plot_l, sigma, dw)

    # Atualiza os limites horizontais do gráfico de simulação.
    def _update_x(self, plot, sigma, dw, shift=0.0):
        centers = [self.nu0_global.value() + shift + line.deslocamento_mhz
                   for line in LINHAS]
        lo = min(centers) - dw - max(120, 3 * sigma)
        hi = max(centers) + dw + max(120, 3 * sigma)
        # Evita que linhas importantes sejam cortadas em T e v altos.
        plot.setXRange(max(float(self.nu[0]), lo),
                       min(float(self.nu[-1]), hi), padding=.025)

    # Atualiza os limites verticais do gráfico de simulação.
    @staticmethod
    def _update_y(plot, y):
        high = float(np.nanmax(y)) if len(y) else 1.0
        plot.setYRange(-0.05 * max(high, .1), 1.09 * max(high, .1), padding=0)

    # Restaura os parâmetros iniciais da simulação.
    def reset_parameters(self):
        controls = (
            (self.nu0_global, 0.0),
            (self.temperature_t, self.default_temperature),
            (self.temperature_l, self.default_temperature),
            (self.velocity_l, self.default_velocity),
        )
        for w, value in controls:
            w.blockSignals(True)
            try:
                w.setValue(value)
            finally:
                w.blockSignals(False)
        for spin in (self.temperature_t, self.temperature_l, self.velocity_l):
            spin._yb_sync_slider(spin.value())
        self.refresh()

    # Exibe a tabela de transições e pesos usados no modelo.
    def show_lines_table(self):
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Componentes isotópicas e hiperfinas — 399 nm")
        dlg.resize(700, 430)
        layout = QtWidgets.QVBoxLayout(dlg)
        layout.addWidget(QtWidgets.QLabel(
            "Shifts relativos à linha do ¹⁷⁴Yb. "
            "O shift global move todos os centros simultaneamente."))
        table = QtWidgets.QTableWidget(len(LINHAS), 4)
        table.setHorizontalHeaderLabels([
            "Transição", "Shift (MHz)", "Centro atual (MHz)", "Peso relativo"])
        for i, line in enumerate(LINHAS):
            values = (
                line.rotulo,
                f"{line.deslocamento_mhz:+.3f}",
                f"{self.nu0_global.value() + line.deslocamento_mhz:+.3f}",
                f"{line.amplitude:.4f}",
            )
            for j, value in enumerate(values):
                table.setItem(i, j, QtWidgets.QTableWidgetItem(value))
        if hasattr(QtWidgets.QAbstractItemView, "EditTrigger"):
            table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        else:
            table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        table.resizeColumnsToContents()
        layout.addWidget(table)
        close = QtWidgets.QPushButton("Fechar")
        close.clicked.connect(dlg.accept)
        layout.addWidget(close, alignment=_align_center())
        dlg.exec() if hasattr(dlg, "exec") else dlg.exec_()


# ============================================================================
# Página de prévia, ajuste e resultados
# ============================================================================

# Aba de PREVISUALIZAÇÃO + AJUSTE da OD. Não modifica a simulação.
#
# A aba lê APENAS os conjuntos já salvos e calibrados por gui.Analyzer.
# Os parâmetros iniciais podem ser copiados da simulação, ou editados.
# O botão "Prévia" NÃO executa ajuste não linear; ajusta somente a escala A.


# Gerencia dados calibrados, prévia independente, otimização, resultados por conjunto e exportações.
class FitYbTab(QtWidgets.QWidget):
    # Monta controles roláveis, gráficos dos dois canais, botões de prévia e indicadores de resultado.
    def __init__(self, analyzer):
        super().__init__()
        self.analyzer = analyzer
        self.x = None
        self.y_long = None
        self.y_trans = None
        self.result = None
        self._key = None
        self._busy = False
        self._preview_coefficients = None
        self.saved_fits = {}  # id_conjunto -> (contexto, ResultadoFit)
        self.imported_sets = {}  # id externo -> DatasetImportado (independente da RUN)
        self._import_seq = 0

        outer = QtWidgets.QVBoxLayout(self)
        intro = QtWidgets.QLabel(
            '<b>Fit espectral do Yb.</b> Selecione um conjunto e ajuste a prévia antes '
            'da otimização. Frequências relativas à calibração do FP; o zero '
            'não é uma referência atômica absoluta.')
        intro.setWordWrap(True)
        outer.addWidget(intro)

        # Lateral de controles rolável + gráficos com toda a altura disponível.
        # O redimensionador permite ajustar a proporção à resolução do monitor.
        horizontal = (QtCore.Qt.Orientation.Horizontal
                      if hasattr(QtCore.Qt, 'Orientation') else QtCore.Qt.Horizontal)
        self.panels = QtWidgets.QSplitter(horizontal)
        self.panels.setChildrenCollapsible(False)
        outer.addWidget(self.panels, stretch=1)

        side_scroll = QtWidgets.QScrollArea()
        side_scroll.setWidgetResizable(True)
        side_scroll.setMinimumWidth(390)
        side_widget = QtWidgets.QWidget()
        side_layout = QtWidgets.QVBoxLayout(side_widget)
        side_layout.setContentsMargins(8, 8, 8, 8)
        side_layout.setSpacing(10)
        side_layout.setSizeConstraint(QtWidgets.QLayout.SizeConstraint.SetMinimumSize if hasattr(QtWidgets.QLayout, "SizeConstraint") else QtWidgets.QLayout.SetMinimumSize)
        side_scroll.setWidget(side_widget)
        self.panels.addWidget(side_scroll)

        bar = QtWidgets.QGridLayout()
        bar.setHorizontalSpacing(7)
        bar.setVerticalSpacing(6)
        side_layout.addLayout(bar)
        bar.addWidget(QtWidgets.QLabel('Conjunto:'), 0, 0)
        self.group_combo = QtWidgets.QComboBox()
        self.group_combo.setMinimumWidth(185)
        bar.addWidget(self.group_combo, 0, 1)
        self.btn_refresh = QtWidgets.QPushButton('Atualizar conjuntos')
        self.btn_refresh.clicked.connect(self.refresh_groups)
        bar.addWidget(self.btn_refresh, 1, 0)
        self.btn_import = QtWidgets.QPushButton('Importar conjunto CSV / ZIP')
        self.btn_import.clicked.connect(self.import_dataset)
        bar.addWidget(self.btn_import, 7, 0, 1, 2)
        self.btn_copy = QtWidgets.QPushButton('Usar valores da simulação')
        self.btn_copy.clicked.connect(self.copy_from_simulation)
        bar.addWidget(self.btn_copy, 1, 1)
        self.btn_preview = QtWidgets.QPushButton('Atualizar prévia')
        self.btn_preview.clicked.connect(self.preview)
        bar.addWidget(self.btn_preview, 2, 0)
        self.chk_show_preview = QtWidgets.QCheckBox('Exibir prévia (azul)')
        self.chk_show_preview.setChecked(True)
        self.chk_show_preview.setToolTip(
            'Oculta ou mostra a curva azul nos dois canais, sem apagar os dados '
            'experimentais, o fit vermelho ou os parâmetros calculados.')
        bar.addWidget(self.chk_show_preview, 2, 1)
        self.btn_fit = QtWidgets.QPushButton('Executar FIT')
        self.btn_fit.clicked.connect(self.do_fit)
        bar.addWidget(self.btn_fit, 3, 0)
        self.btn_export = QtWidgets.QPushButton('Exportar fit CSV + JSON')
        self.btn_export.clicked.connect(self.export)
        bar.addWidget(self.btn_export, 3, 1)
        self.btn_export_summary = QtWidgets.QPushButton('Resumo dos fits (.csv)')
        self.btn_export_summary.clicked.connect(self.export_summary)
        bar.addWidget(self.btn_export_summary, 4, 0, 1, 2)
        self.btn_recalculate_amplitude = QtWidgets.QPushButton('Recalcular amplitudes da prévia')
        self.btn_recalculate_amplitude.setToolTip(
            'Reestima as amplitudes UMA VEZ usando os parâmetros atuais; '
            'elas permanecem constantes nas mudanças seguintes.')
        self.btn_recalculate_amplitude.clicked.connect(self.recalculate_preview_amplitudes)
        bar.addWidget(self.btn_recalculate_amplitude, 6, 0, 1, 2)
        self.btn_gauss_trans = QtWidgets.QPushButton('Fitar picos livres · transversal')
        self.btn_gauss_trans.setToolTip(
            'Detecta os máximos experimentais e ajusta centro, largura, amplitude '
            'com γ fixo na Voigt, sem shifts isotópicos fixos.')
        self.btn_gauss_trans.clicked.connect(self.do_fit_gaussian_trans)
        bar.addWidget(self.btn_gauss_trans, 5, 0, 1, 2)
        self.btn_export_image = QtWidgets.QPushButton('Exportar fit + parâmetros (.png)')
        self.btn_export_image.setToolTip('Salva uma figura de 300 dpi com os dados, curvas ajustadas e parâmetros.')
        self.btn_export_image.setEnabled(False)
        self.btn_export_image.clicked.connect(self.export_image)
        bar.addWidget(self.btn_export_image, 8, 0, 1, 2)
        self.lbl_group_heat = QtWidgets.QLabel(heat_label({}))
        self.lbl_group_heat.setWordWrap(True)
        bar.addWidget(self.lbl_group_heat, 9, 0, 1, 2)
        bar.setColumnStretch(1, 1)

        # Mesmo controle da aba de detuning, acessível aqui sem refazer grupos.
        polarity_row = QtWidgets.QVBoxLayout()
        side_layout.addLayout(polarity_row)
        polarity_row.addWidget(QtWidgets.QLabel('Sentido físico da varredura:'))
        self.fit_polarity = QtWidgets.QComboBox()
        self.fit_polarity.addItems([
            analyzer.det_polarity.itemText(i)
            for i in range(analyzer.det_polarity.count())
        ])
        self.fit_polarity.setCurrentIndex(analyzer.det_polarity.currentIndex())
        self.fit_polarity.setToolTip(
            'Mesmas opções da aba de detuning. Trocar aqui atualiza o sentido '
            'da frequência para os conjuntos já salvos, sem alterar a OD.')
        polarity_row.addWidget(self.fit_polarity)
        self.fit_polarity.currentIndexChanged.connect(self.set_polarity_from_fit)
        analyzer.det_polarity.currentIndexChanged.connect(self.sync_polarity_from_od)

        settings = QtWidgets.QVBoxLayout()
        side_layout.addLayout(settings)
        box = QtWidgets.QGroupBox('Valores iniciais (modelo da simulação)')
        settings.addWidget(box)
        grid = QtWidgets.QGridLayout(box)
        self.nu0 = self._spin(-100000, 100000, 0, 10, 2, ' MHz')
        self.sigma_t = self._spin(1, 2000, 45, 2, 2, ' MHz')
        self.sigma_l = self._spin(1, 2000, 45, 2, 2, ' MHz')
        self.dw = self._spin(0, 2500, 250, 5, 2, ' MHz')
        self.nu0.setToolTip('Centro da referência 174Yb (MHz)')
        self.dw.setToolTip('Módulo do deslocamento Doppler, em MHz (não angular)')
        for row, (name, control) in enumerate((
                ('ν₀ · referência 174Yb', self.nu0),
                ('σ transversal', self.sigma_t),
                ('σ longitudinal', self.sigma_l),
                ('Δν Doppler longitudinal |·|', self.dw))):
            grid.addWidget(QtWidgets.QLabel(name), row, 0)
            grid.addWidget(control, row, 1)
        grid.addWidget(QtWidgets.QLabel('Transversal: Δν Doppler = 0 MHz (fixo)'), 4, 0, 1, 2)
        grid.addWidget(QtWidgets.QLabel('Voigt: γ fixo = 14,565 MHz (FWHM 29,13 MHz)'), 5, 0, 1, 2)
        grid.setColumnStretch(1, 1)
        flags = QtWidgets.QGroupBox('Opções do ajuste')
        settings.addWidget(flags)
        options = QtWidgets.QVBoxLayout(flags)
        self.use_long = QtWidgets.QCheckBox('Usar longitudinal')
        self.use_long.setChecked(True)
        self.use_trans = QtWidgets.QCheckBox('Usar transversal')
        self.use_trans.setChecked(True)
        self.profile_combo = QtWidgets.QComboBox()
        self.profile_combo.addItems(['Gaussiana', 'Voigt'])
        self.profile_combo.setToolTip('Gaussiana: σ. Voigt: convolução gaussiana-lorentziana, σ livre e γ fixo no fit.')
        profile_row = QtWidgets.QHBoxLayout()
        profile_row.addWidget(QtWidgets.QLabel('Função do fit:'))
        profile_row.addWidget(self.profile_combo, 1)
        options.addLayout(profile_row)
        self.preview_amp_long = self._spin(0, 1e6, 1.0, .01, 6, ' OD')
        self.preview_amp_trans = self._spin(0, 1e6, 1.0, .01, 6, ' OD')
        amps = QtWidgets.QGroupBox('Amplitudes editáveis da prévia')
        amps_form = QtWidgets.QFormLayout(amps)
        amps_form.addRow('A longitudinal', self.preview_amp_long)
        amps_form.addRow('A transversal', self.preview_amp_trans)
        options.addWidget(amps)
        self.allow_offset = QtWidgets.QCheckBox('Ajustar offsets residuais de OD')
        self.allow_offset.setChecked(False)
        self.allow_offset.setToolTip('Fundo C adicional após a baseline. Desligado por padrão.')
        self.btn_mirror_preview = QtWidgets.QPushButton('Espelhar prévia (azul)')
        self.btn_mirror_preview.setCheckable(True)
        self.btn_mirror_preview.setToolTip(
            'Reflete o espectro TEÓRICO horizontalmente em torno de ν₀ no eixo '
            'de MHz, sem alterar a OD medida nem o sentido da varredura. '
            'A opção também é usada ao Executar FIT.')
        options.addWidget(self.use_long)
        options.addWidget(self.use_trans)
        options.addWidget(self.allow_offset)
        options.addWidget(self.btn_mirror_preview)
        options.addStretch(1)

        self.lbl_phys = QtWidgets.QLabel()
        self.lbl_phys.setObjectName('pageSubtitle')
        self.lbl_phys.setWordWrap(True)
        side_layout.addWidget(self.lbl_phys)
        self.lbl_status = QtWidgets.QLabel('Calcule a OD, salve um conjunto e abra esta aba.')
        self.lbl_status.setObjectName('pageSubtitle')
        self.lbl_status.setWordWrap(True)
        side_layout.addWidget(self.lbl_status)

        # Resultados recolhíveis: somente o cabeçalho permanece ao minimizar.
        self.fit_summary = QtWidgets.QFrame()
        self.fit_summary.setObjectName('ybResultStrip')
        policy = getattr(QtWidgets.QSizePolicy, 'Policy', QtWidgets.QSizePolicy)
        self.fit_summary.setSizePolicy(policy.Preferred, policy.Maximum)
        summary = QtWidgets.QVBoxLayout(self.fit_summary)
        summary.setContentsMargins(8, 6, 8, 6)
        summary.setSpacing(4)
        heading_row = QtWidgets.QHBoxLayout()
        title = QtWidgets.QLabel('RESULTADOS · FIT Yb')
        title.setObjectName('ybResultHeading')
        heading_row.addWidget(title)
        self.fit_state = QtWidgets.QLabel('Nenhum fit calculado')
        self.fit_state.setObjectName('ybFitState')
        self.fit_state.setWordWrap(True)
        heading_row.addWidget(self.fit_state)
        heading_row.addStretch(1)
        self.btn_toggle_results = QtWidgets.QPushButton('Recolher ▲')
        self.btn_toggle_results.setObjectName('ybDetailsButton')
        self.btn_toggle_results.setCheckable(True)
        self.btn_toggle_results.setChecked(True)
        self.btn_toggle_results.setToolTip('Recolhe os resultados e amplia os gráficos, sem apagar o fit.')
        heading_row.addWidget(self.btn_toggle_results)
        summary.addLayout(heading_row)

        # Ao ocultar o corpo inteiro, o layout devolve sua altura aos gráficos.
        self.fit_results_body = QtWidgets.QWidget()
        body = QtWidgets.QVBoxLayout(self.fit_results_body)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(4)
        summary.addWidget(self.fit_results_body)
        self.btn_fit_details = QtWidgets.QPushButton('Ver parâmetros completos')
        self.btn_fit_details.setObjectName('ybDetailsButton')
        self.btn_fit_details.setEnabled(False)
        self.btn_fit_details.clicked.connect(self.show_fit_details)
        body.addWidget(self.btn_fit_details)
        metrics_row = QtWidgets.QGridLayout()
        metrics_row.setHorizontalSpacing(6)
        metrics_row.setVerticalSpacing(6)
        self.fit_metrics = {}
        for i, (key, title) in enumerate((
            ('nu0', 'ν₀ · referência'),
            ('temp_t', 'T transversal'),
            ('temp_l', 'T longitudinal'),
            ('velocity', '|v_CM|'),
            ('amp_l', 'A · longitudinal'),
            ('amp_t', 'A · transversal'),
            ('r2_t', 'R² transversal'),
            ('r2_l', 'R² longitudinal'),
        )):
            self.fit_metrics[key] = self._metric_widget(
                metrics_row, title, row=i // 4, col=i % 4)
        body.addLayout(metrics_row)
        self.fit_alert = QtWidgets.QLabel('')
        self.fit_alert.setObjectName('ybFitAlert')
        self.fit_alert.setVisible(False)
        self.fit_alert.setWordWrap(True)
        body.addWidget(self.fit_alert)
        self.btn_toggle_results.toggled.connect(self._toggle_results)
        side_layout.addStretch(1)
        self._result_details_text = ''

        plot_panel = QtWidgets.QWidget()
        plot_layout = QtWidgets.QVBoxLayout(plot_panel)
        plot_layout.setContentsMargins(0, 0, 0, 0)
        plot_layout.setSpacing(6)
        plot_layout.addWidget(self.fit_summary)
        win = pg.GraphicsLayoutWidget()
        plot_layout.addWidget(win, 1)
        plot_panel.setMinimumWidth(520)
        self.panels.addWidget(plot_panel)
        self.panels.setStretchFactor(0, 0)
        self.panels.setStretchFactor(1, 1)
        self.panels.setSizes([430, 930])
        self.p_long = win.addPlot(row=0, col=0, title='Longitudinal: OD experimental + simulação + fit')
        self.p_trans = win.addPlot(row=1, col=0, title='Transversal: OD experimental + simulação + fit')
        self.p_trans.setXLink(self.p_long)
        self.p_long.setLabel('left', 'OD longitudinal')
        self.p_trans.setLabel('left', 'OD transversal')
        self.p_trans.setLabel('bottom', 'Detuning relativo ao FP', units='MHz')
        for p in (self.p_long, self.p_trans):
            p.getAxis('bottom').enableAutoSIPrefix(False)
            p.showGrid(x=True, y=True, alpha=.13)
            p.addLegend(offset=(-8, 8))
        kw = dict(autoDownsample=True, clipToView=True)
        self.raw_long = self.p_long.plot(pen=pg.mkPen((255, 214, 62), width=1.4),
                                         name='OD observada', connect='finite', **kw)
        self.raw_trans = self.p_trans.plot(pen=pg.mkPen((255, 97, 187), width=1.4),
                                          name='OD observada', connect='finite', **kw)
        self.prev_long = self.p_long.plot(pen=pg.mkPen((46, 208, 230), width=2),
                                         name='Prévia', connect='finite')
        self.prev_trans = self.p_trans.plot(pen=pg.mkPen((46, 208, 230), width=2),
                                           name='Prévia', connect='finite')
        self.fit_long = self.p_long.plot(pen=pg.mkPen((255, 82, 82), width=2.5),
                                        name='Fit', connect='finite')
        self.fit_trans = self.p_trans.plot(pen=pg.mkPen((255, 82, 82), width=2.5),
                                          name='Fit', connect='finite')
        self.gauss_components = [self.p_trans.plot(
            pen=pg.mkPen((109, 224, 161, 165), width=1.35,
                         style=QtCore.Qt.PenStyle.DashLine if hasattr(QtCore.Qt, 'PenStyle')
                         else QtCore.Qt.DashLine)) for _ in range(12)]
        # Controle VISUAL apenas: nao apaga os dados da previa nem modifica
        # o ajuste. A escolha permanece ativa ao trocar de conjunto/RUN.
        self.chk_show_preview.toggled.connect(self.set_preview_visibility)
        self.set_preview_visibility(self.chk_show_preview.isChecked())

        self.group_combo.currentIndexChanged.connect(self.load_selected)
        for spin in (self.nu0, self.sigma_t, self.sigma_l, self.dw):
            spin.valueChanged.connect(self.parameters_changed)
        for chk in (self.use_long, self.use_trans, self.allow_offset):
            chk.toggled.connect(self.parameters_changed)
        self.profile_combo.currentIndexChanged.connect(self.profile_changed)
        self.preview_amp_long.valueChanged.connect(self.update_preview_amplitudes)
        self.preview_amp_trans.valueChanged.connect(self.update_preview_amplitudes)
        self.btn_mirror_preview.toggled.connect(self.set_mirror_preview)
        self.profile_changed()

    def _toggle_results(self, expanded):
        """Altera somente a apresentação; preserva curvas e parâmetros do fit."""
        self.fit_results_body.setVisible(bool(expanded))
        self.btn_toggle_results.setText('Recolher ▲' if expanded else 'Expandir ▼')
        self.btn_toggle_results.setToolTip(
            'Recolhe os resultados e amplia os gráficos, sem apagar o fit.' if expanded
            else 'Mostra os parâmetros e avisos do último ajuste.')
        self.fit_summary.updateGeometry()

    # Cria um cartão de resultado e devolve o rótulo que recebe o valor.
    @staticmethod
    def _metric_widget(layout, title, row=None, col=None):
        frame = QtWidgets.QFrame()
        frame.setObjectName('ybMetric')
        column = QtWidgets.QVBoxLayout(frame)
        column.setContentsMargins(9, 4, 9, 4)
        column.setSpacing(1)
        label = QtWidgets.QLabel(title)
        label.setObjectName('ybMetricTitle')
        value = QtWidgets.QLabel('—')
        value.setObjectName('ybMetricValue')
        value.setMinimumWidth(90)
        column.addWidget(label)
        column.addWidget(value)
        if row is None:
            layout.addWidget(frame, 1)
        else:
            layout.addWidget(frame, row, col)
        return value

    # Formata valores de resultado e unidades, tratando NaN e ausentes.
    @staticmethod
    def _numeric(value, format_spec='.3f', unit=''):
        try:
            val = float(value)
            return (format(val, format_spec) + (' ' + unit if unit else '')
                    if np.isfinite(val) else '—')
        except (TypeError, ValueError):
            return '—'

    # Atualiza o estado visual do painel de resultado.
    def _set_summary_status(self, status, text):
        self.fit_state.setText(text)
        self.fit_state.setProperty('fitState', status)
        self.fit_state.style().unpolish(self.fit_state)
        self.fit_state.style().polish(self.fit_state)

    # Abre os parâmetros completos do ajuste atual.
    def show_fit_details(self):
        if not self._result_details_text:
            return
        QtWidgets.QMessageBox.information(
            self, 'Parâmetros completos · fit OD de Yb', self._result_details_text)

    # Cria campo de valor inicial ou amplitude com limites, precisão e sufixo.
    @staticmethod
    def _spin(low, high, start, step, decimals, suffix):
        sp = QtWidgets.QDoubleSpinBox()
        sp.setRange(low, high)
        sp.setDecimals(decimals)
        sp.setSingleStep(step)
        sp.setValue(start)
        sp.setSuffix(suffix)
        sp.setMinimumWidth(140)
        return sp

    # Lê os controles da prévia e cria a estrutura Palpites usada pelo modelo.
    def _params(self):
        return Palpites(
            nu0_mhz=self.nu0.value(), sigma_trans_mhz=self.sigma_t.value(),
            sigma_long_mhz=self.sigma_l.value(), delta_omega_mhz=self.dw.value(),
            perfil=('voigt' if self.profile_combo.currentIndex() == 1 else 'gaussiana'))

    # Atualiza a prévia quando o perfil espectral é alterado.
    def profile_changed(self, *args):
        self.parameters_changed()

    # Altera somente as amplitudes do cache da prévia; não recalcula automaticamente as escalas.
    def update_preview_amplitudes(self, *args):
        # Muda apenas A de cada canal; não reestima outro parâmetro.
        if self._busy or self.x is None:
            return
        if self._preview_coefficients is None:
            self.preview()
        if self._preview_coefficients is None:
            return
        self._preview_coefficients['A_long'] = self.preview_amp_long.value()
        self._preview_coefficients['A_trans'] = self.preview_amp_trans.value()
        self._clear_fit_only()
        self.preview()

    # Sincroniza os campos com o cache, bloqueando sinais para evitar recursão.
    def _sync_amplitude_fields(self):
        if self._preview_coefficients is None:
            return
        for widget, key in ((self.preview_amp_long, 'A_long'),
                            (self.preview_amp_trans, 'A_trans')):
            widget.blockSignals(True)
            try:
                widget.setValue(float(self._preview_coefficients[key]))
            finally:
                widget.blockSignals(False)

    # Atualiza equivalências físicas, invalida o fit anterior e redesenha a prévia.
    def parameters_changed(self, *args):
        if self._busy:
            return
        p = self._params()
        self.lbl_phys.setText(
            f'Equivalências: T_trans={temperatura_de_sigma(p.sigma_trans_mhz):.3f} K; '
            f'T_long={temperatura_de_sigma(p.sigma_long_mhz):.3f} K; '
            f'|v_CM,long|={velocidade_de_deslocamento(p.delta_omega_mhz):.3f} m/s; '
            'ΔνD,trans=0 MHz (fixo).')
        self._clear_fit_only()
        self.preview()

    def set_preview_visibility(self, visible):
        """Exibe ou oculta apenas as previas (ciano) nos dois canais."""
        self.prev_long.setVisible(bool(visible))
        self.prev_trans.setVisible(bool(visible))

    def set_mirror_preview(self, enabled):
        """Ativa/refaz a orientação do modelo no eixo de frequência."""
        self.btn_mirror_preview.setText(
            'Restaurar prévia (azul)' if enabled else 'Espelhar prévia (azul)')
        self.parameters_changed()

    def set_polarity_from_fit(self, index):
        """Encaminha a escolha ao controle original da aba OD/Detuning."""
        if index >= 0 and index != self.analyzer.det_polarity.currentIndex():
            self.analyzer.det_polarity.setCurrentIndex(index)

    def sync_polarity_from_od(self, index):
        """Mantém ambos os menus sincronizados e atualiza o conjunto ativo."""
        if self.fit_polarity.currentIndex() != index:
            self.fit_polarity.blockSignals(True)
            try:
                self.fit_polarity.setCurrentIndex(index)
            finally:
                self.fit_polarity.blockSignals(False)
        if hasattr(self, 'raw_long'):
            self.load_selected()
            self._key = self._signature()

    # Limpa resultados e curvas de fit sem apagar os dados observados.
    def _clear_fit_only(self):
        self.result = None
        self.fit_long.setData([], [])
        self.fit_trans.setData([], [])
        for curve in self.gauss_components:
            curve.setData([], [])
        for item in self.fit_metrics.values():
            item.setText('—')
        self.fit_alert.setText('')
        self.fit_alert.setVisible(False)
        self._result_details_text = ''
        self.btn_fit_details.setEnabled(False)
        self.btn_export_image.setEnabled(False)
        self._set_summary_status('idle', 'Sem resultado atualizado')

    def reset_run(self):
        """Chamado quando outra RUN é carregada, ou quando OD/FP é substituída."""
        self._key = None
        self._preview_coefficients = None
        self.saved_fits.clear()
        self.imported_sets.clear()
        self._import_seq = 0
        self.x = self.y_long = self.y_trans = None
        self.group_combo.blockSignals(True)
        self.group_combo.clear()
        self.group_combo.blockSignals(False)
        for curve in (self.raw_long, self.raw_trans, self.prev_long,
                      self.prev_trans, self.fit_long, self.fit_trans):
            curve.setData([], [])
        self._clear_fit_only()
        self.lbl_group_heat.setText(heat_label({}))
        self.lbl_status.setText('Nova RUN/OD/FP. Gere OD e selecione um conjunto.')

    # Identifica a calibração, OD, polaridade e modelo associados a um resultado.
    def _context_key(self):
        a = self.analyzer
        return (str(a.path), id(a.result), id(a.od_values['long']),
                id(a.od_values['trans']),
                a.det_reference.value(), a.det_polarity.currentIndex(),
                self.btn_mirror_preview.isChecked(),
                self.profile_combo.currentIndex())

    # Identifica mudanças no conjunto de dados ou no contexto da análise.
    def _signature(self):
        a = self.analyzer
        return (*self._context_key(),
                tuple((g['id'], g['inicio'], g['fim']) for g in a.groups),
                tuple(self.imported_sets))

    def refresh_groups(self, *args):
        """Atualiza lista e converte para MHz somente quando há conjunto válido."""
        a = self.analyzer
        old_id = self.group_combo.currentData()
        self._busy = True
        try:
            self.group_combo.blockSignals(True)
            self.group_combo.clear()
            for g in a.groups:
                self.group_combo.addItem(g['nome'] + ' [' + g.get('sentido_modulacao', 'desconhecido') + ']', userData=g['id'])
            for ident, dataset in self.imported_sets.items():
                self.group_combo.addItem('↳ Importado: ' + dataset.nome + ' [' + dataset.sentido_modulacao + ']', userData=ident)
            if old_id is not None:
                idx = self.group_combo.findData(old_id)
                if idx >= 0:
                    self.group_combo.setCurrentIndex(idx)
            self.group_combo.blockSignals(False)
        finally:
            self._busy = False
        self._key = self._signature()
        self.load_selected()

    # Atualiza os conjuntos ao entrar na página se o contexto mudou.
    def on_show(self):
        if self._signature() != self._key:
            self.refresh_groups()

    # Importa conjuntos CSV/ZIP independentes da RUN e registra seus identificadores.
    def import_dataset(self):
        # Importa CSV independente ou todos os conjuntos de um ZIP para o Fit.
        folder = str(self.analyzer.path.parent if self.analyzer.path is not None
                     else Path.cwd())
        filename, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, 'Importar conjunto diretamente no Fit', folder,
            'Conjuntos Yb (*.csv *.zip);;CSV (*.csv);;ZIP (*.zip)')
        if not filename:
            return
        try:
            path = Path(filename)
            if path.suffix.lower() == '.zip':
                loaded = import_zip(path)
            elif path.suffix.lower() == '.csv':
                loaded = [parse_csv(path.read_bytes(), str(path))]
            else:
                raise ValueError('Selecione um arquivo CSV ou ZIP.')
        except (OSError, ValueError, UnicodeError, KeyError, TypeError, zipfile.BadZipFile) as exc:
            QtWidgets.QMessageBox.warning(self, 'Falha ao importar', str(exc))
            return
        if not loaded:
            return
        last = None
        for data in loaded:
            self._import_seq += 1
            last = f'import:{self._import_seq}'
            self.imported_sets[last] = data
        self.analyzer._set_run_tabs_available(self.analyzer.has_run)
        self.refresh_groups()
        if last is not None:
            position = self.group_combo.findData(last)
            if position >= 0:
                self.group_combo.setCurrentIndex(position)
        self.analyzer.tabs.setCurrentWidget(self)

    # Carrega e ordena o conjunto escolhido e restaura resultados compatíveis, se houver.
    def load_selected(self, *args):
        if self._busy:
            return
        self._preview_coefficients = None
        a = self.analyzer
        gid = self.group_combo.currentData()
        external = self.imported_sets.get(gid) if isinstance(gid, str) else None
        g = next((group for group in a.groups if group['id'] == gid), None)
        self._clear_fit_only()
        self.lbl_group_heat.setText(heat_label(self._heat_for_group(gid) if g is not None or external is not None else {}))
        if g is None and external is None:
            self.x = self.y_long = self.y_trans = None
            for c in (self.raw_long, self.raw_trans, self.prev_long, self.prev_trans):
                c.setData([], [])
            self.lbl_status.setText('Selecione um conjunto salvo ou importe um CSV/ZIP.')
            return
        try:
            if external is not None:
                xx = external.detuning_mhz
                yl, yt = external.od_longitudinal, external.od_transversal
                name = external.nome
            else:
                dat = a._prepared_group(g)
                direction = +1 if a.det_polarity.currentIndex() == 0 else -1
                xx = dat.detuning(referencia_mhz=a.det_reference.value(), sinal=direction)
                yl, yt = dat.od_longitudinal, dat.od_transversal
                name = g['nome']
            order = np.argsort(xx)
            self.x = np.asarray(xx[order], float)
            self.y_long = np.asarray(yl[order], float)
            self.y_trans = np.asarray(yt[order], float)
        except ValueError as exc:
            self.x = self.y_long = self.y_trans = None
            for c in (self.raw_long, self.raw_trans, self.prev_long, self.prev_trans):
                c.setData([], [])
            self.lbl_status.setText(f'Não é possível analisar o conjunto: {exc}')
            return
        self.raw_long.setData(self.x, self.y_long)
        self.raw_trans.setData(self.x, self.y_trans)
        self.lbl_status.setText(
            f'{name}: {len(self.x)} pontos; {self.x.min():.1f} a {self.x.max():.1f} MHz. ' +
            ('Importado: o detuning já está salvo no arquivo e não é recalibrado.'
             if external is not None else 'Eixo segundo FP, polaridade e referência atuais.'))
        self.preview()
        old = self.saved_fits.get(gid)
        if old is not None and old['context'] == self._context_key():
            self._display_result(old['result'])
            self.lbl_status.setText(f'{name}: resultado anterior recuperado nesta sessão.')
        self.p_long.enableAutoRange()
        self.p_trans.enableAutoRange()

    # Copia os valores iniciais da simulação sem alterar o motor de ajuste.
    def copy_from_simulation(self):
        sim = self.analyzer.tab_simulacao
        self._busy = True
        try:
            for spin, value in (
                    (self.nu0, sim.nu0_global.value()),
                    (self.sigma_t, sim.sigma_t.value()),
                    (self.sigma_l, sim.sigma_l.value()),
                    (self.dw, sim.dw_l.value())):
                spin.setValue(value)
        finally:
            self._busy = False
        self.parameters_changed()

    # Desenha o modelo nos dados, conservando amplitudes em cache até recálculo explícito.
    def preview(self, *args):
        if self.x is None:
            return
        try:
            ylong, ytrans, amps = sobreposicao_manual(
                self.x, self.y_long, self.y_trans, self._params(),
                allow_offset=self.allow_offset.isChecked(),
                mirror_model=self.btn_mirror_preview.isChecked(),
                fixed_coefficients=self._preview_coefficients)
        except ValueError as e:
            self.lbl_status.setText(f'Prévia indisponível: {e}')
            return
        if self._preview_coefficients is None:
            self._preview_coefficients = amps.copy()
            self._sync_amplitude_fields()
        self.prev_long.setData(self.x, ylong if self.use_long.isChecked() else np.full(len(self.x), np.nan))
        self.prev_trans.setData(self.x, ytrans if self.use_trans.isChecked() else np.full(len(self.x), np.nan))
        self.lbl_phys.setText(
            f'Transversal: T={temperatura_de_sigma(self.sigma_t.value()):.2f} K, '
            'ΔνD=0 MHz (fixo), '
            f'A prévia={amps["A_trans"]:.4g}; '
            f'Longitudinal: T={temperatura_de_sigma(self.sigma_l.value()):.2f} K, '
            f'|v_CM|={velocidade_de_deslocamento(self.dw.value()):.3f} m/s, '
            f'A prévia={amps["A_long"]:.4g}. '
            'Amplitudes e offsets da prévia fixos; use Recalcular amplitudes para atualizar.'
            + (' Modelo espelhado em torno de ν₀.'
               if self.btn_mirror_preview.isChecked() else ''))

    def recalculate_preview_amplitudes(self, *args):
        """Reestima as amplitudes a pedido; sincroniza campos editáveis."""
        self._preview_coefficients = None
        self.preview()
        self._sync_amplitude_fields()

    # Exibe curvas ajustadas, temperaturas, velocidade, qualidade e alertas.
    def _display_result(self, result):
        self.result = result
        self.btn_export_image.setEnabled(True)
        for curve in self.gauss_components:
            curve.setData([], [])
        for curve, comp in zip(self.gauss_components,
                               result.params.get('picos_transversais', [])):
            center, sigma, amp = (comp['centro_mhz'], comp['sigma_mhz'],
                                  comp['amplitude'])
            curve.setData(self.x, result.params['C_trans'] +
                          amp * perfil_unitario(self.x, center, sigma,
                          perfil=comp.get('perfil', 'gaussiana'),
                          gamma_mhz=comp.get('gamma_mhz', 0.0)))
        self.fit_long.setData(self.x, result.curva_longitudinal if result.used_longitudinal
                              else np.full(len(self.x), np.nan))
        self.fit_trans.setData(self.x, result.curva_transversal if result.used_transversal
                               else np.full(len(self.x), np.nan))
        p = result.params
        numeric = self._numeric
        self.fit_metrics['nu0'].setText(numeric(p.get('nu0_mhz'), '+.1f', 'MHz'))
        self.fit_metrics['temp_t'].setText(
            numeric(p.get('T_trans_K'), '.3f', 'K') if result.used_transversal else '—')
        self.fit_metrics['temp_l'].setText(
            numeric(p.get('T_long_K'), '.3f', 'K') if result.used_longitudinal else '—')
        self.fit_metrics['velocity'].setText(
            numeric(p.get('v_cm_m_s'), '.2f', 'm/s') if result.used_longitudinal else '—')
        self.fit_metrics['amp_l'].setText(
            numeric(p.get('A_long'), '.5g') if result.used_longitudinal else '—')
        self.fit_metrics['amp_t'].setText(
            numeric(p.get('A_trans'), '.5g') if result.used_transversal else '—')
        self.fit_metrics['r2_t'].setText(
            numeric(result.r2_transversal) if result.used_transversal else '—')
        self.fit_metrics['r2_l'].setText(
            numeric(result.r2_longitudinal) if result.used_longitudinal else '—')
        alert = str(result.alerta or '').strip()
        used_r2 = ([result.r2_longitudinal] if result.used_longitudinal else []) + (
            [result.r2_transversal] if result.used_transversal else [])
        low_fit = any((not np.isfinite(float(r)) or float(r) < 0.80) for r in used_r2)
        flagged = bool(alert) or low_fit or not result.success
        state = 'error' if not result.success else ('warn' if flagged else 'ok')
        self._set_summary_status(
            state, 'Não convergiu' if not result.success else
            ('Convergiu · revisar qualidade' if flagged else 'Convergência numérica'))
        caution = (alert if alert else 'R² baixo ou indisponível; inspecione as curvas e resíduos.'
                   if low_fit else '')
        # Não deixar avisos muito longos alargarem ou comprimirem os gráficos.
        self.fit_alert.setText('Atenção: ' + (caution[:125] + '…' if len(caution) > 125 else caution))
        self.fit_alert.setToolTip(caution + '\nFit convergente não prova validade física dos parâmetros.')
        self.fit_alert.setVisible(bool(caution))
        self.btn_fit_details.setEnabled(True)
        self._result_details_text = (
            f"Perfil: {p.get('perfil', 'gaussiana').capitalize()}\n"
            f"Fit: {'convergiu' if result.success else 'não convergiu'} "
            f"({result.nfev} avaliações)\n\n"
            f"ν₀ = {numeric(p.get('nu0_mhz'), '+.3f', 'MHz')}\n"
            f"σ transversal = {numeric(p.get('sigma_trans_mhz'), '.3f', 'MHz')}\n"
            f"γ transversal (fixo) = {numeric(p.get('gamma_trans_mhz'), '.3f', 'MHz') if p.get('perfil') == 'voigt' and 'picos_transversais' not in p else '—'}\n"
            f"T transversal = {numeric(p.get('T_trans_K'), '.4f', 'K')}\n" +
            ("Δν Doppler transversal = não parametrizado (centros livres)\n" if 'picos_transversais' in p else "Δν Doppler transversal = 0 MHz (fixo; não ajustado)\n") +
            f"Modelo transversal = sem deslocamento Doppler médio\n"
            f"v projetada transversal = {numeric(p.get('v_trans_m_s'), '+.4f', 'm/s')}\n"
            f"σ longitudinal = {numeric(p.get('sigma_long_mhz'), '.3f', 'MHz')}\n"
            f"γ longitudinal (fixo) = {numeric(p.get('gamma_long_mhz'), '.3f', 'MHz') if p.get('perfil') == 'voigt' and result.used_longitudinal else '—'}\n"
            f"T longitudinal = {numeric(p.get('T_long_K'), '.4f', 'K')}\n"
            f"Δν Doppler longitudinal = {numeric(p.get('delta_omega_mhz'), '.3f', 'MHz')}\n"
            f"|v_CM| = {numeric(p.get('v_cm_m_s'), '.4f', 'm/s')}\n\n"
            f"Amplitude transversal A_T = {numeric(p.get('A_trans'), '.6g')}\n"
            f"Amplitude longitudinal A_L = {numeric(p.get('A_long'), '.6g')}\n"
            f"Offset transversal C_T = {numeric(p.get('C_trans'), '.6g')}\n"
            f"Offset longitudinal C_L = {numeric(p.get('C_long'), '.6g')}\n\n"
            f"R² transversal = {numeric(result.r2_transversal, '.4f')}\n"
            f"R² longitudinal = {numeric(result.r2_longitudinal, '.4f')}\n"
            f"Avisos: {alert or 'nenhum aviso automático'}\n\n"
            'Os valores de T e velocidade dependem do modelo de Doppler, '
            'da calibração do FP e da identificação das transições.')
        if 'picos_transversais' in p:
            self._result_details_text += '\n\nPicos individuais (sem shifts isotópicos fixos):\n'
            for comp in p['picos_transversais']:
                self._result_details_text += (
                    f"Pico {comp['pico']}: centro={comp['centro_mhz']:+.3f} MHz, "
                    f"σ={comp['sigma_mhz']:.3f} MHz, "
                    f"γ={comp['gamma_mhz']:.3f} MHz, "
                    f"T_eq={comp['temperatura_equivalente_k']:.4f} K, "
                    f"A={comp['amplitude']:.6g}\n")

    def do_fit_gaussian_trans(self):
        """Ajuste independente apenas do espectro transversal."""
        if self.x is None:
            self.lbl_status.setText('Antes, selecione um conjunto válido.')
            return
        self.btn_gauss_trans.setEnabled(False)
        self._clear_fit_only()
        self._set_summary_status('idle', 'Ajustando picos transversais…')
        QtWidgets.QApplication.processEvents()
        try:
            result = ajustar_picos_transversais(
                self.x, self.y_trans, self._params(),
                allow_offset=self.allow_offset.isChecked(),
                mirror_model=self.btn_mirror_preview.isChecked())
        except (ValueError, RuntimeError, FloatingPointError) as exc:
            self._set_summary_status('error', 'Falha no ajuste de picos')
            self.lbl_status.setText(f'Falha no ajuste de picos: {exc}')
            return
        finally:
            self.btn_gauss_trans.setEnabled(True)
        self._display_result(result)
        gid = self.group_combo.currentData()
        if gid is not None:
            self.saved_fits[gid] = {'context': self._context_key(), 'result': result,
                                    'nome': self.group_combo.currentText()}
        self.lbl_status.setText(
            f'Transversal: perfil {self._params().perfil} por pico, com centro, '
            'σ e amplitude independentes (γ fixo na Voigt); sem distâncias isotópicas fixas.')

    # Executa a otimização do modelo isotópico/hiperfino e guarda o resultado do conjunto.
    def do_fit(self):
        if self.x is None:
            self.lbl_status.setText('Antes, selecione um conjunto válido.')
            return
        self.btn_fit.setEnabled(False)
        self._clear_fit_only()
        self._set_summary_status('idle', 'Calculando fit…')
        self.lbl_status.setText('Otimizando os parâmetros a partir da prévia...')
        QtWidgets.QApplication.processEvents()
        try:
            result = ajustar_espectros(
                self.x, self.y_long, self.y_trans, self._params(),
                usar_long=self.use_long.isChecked(),
                usar_trans=self.use_trans.isChecked(),
                allow_offset=self.allow_offset.isChecked(),
                mirror_model=self.btn_mirror_preview.isChecked())
        except (ValueError, RuntimeError, FloatingPointError) as exc:
            self._set_summary_status('error', 'Falha no ajuste')
            self.lbl_status.setText(f'Falha no ajuste: {exc}')
            return
        finally:
            self.btn_fit.setEnabled(True)
        self._display_result(result)
        gid = self.group_combo.currentData()
        if gid is not None:
            self.saved_fits[gid] = {'context': self._context_key(), 'result': result,
                                    'nome': self.group_combo.currentText()}
        self.lbl_status.setText(
            'Curva vermelha: fit obtido a partir dos chutes iniciais da simulação. '
            'Confirme visualmente resíduos e consistência do FP antes de usar T/v fisicamente.')

    # Obtém os metadados de aquecimento da origem correta do conjunto.
    def _heat_for_group(self, gid):
        external = self.imported_sets.get(gid)
        if external is not None:
            return {'heat_pulse_duration_ms': external.heat_pulse_duration_ms,
                    'heat_pulse_voltage_V': external.heat_pulse_voltage_V}
        return dict(self.analyzer.heat)

    # Identifica a RUN original de um conjunto local ou importado.
    def _run_for_group(self, gid):
        external = self.imported_sets.get(gid)
        if external is not None:
            return external.arquivo_run or external.origem
        return str(self.analyzer.path) if self.analyzer.path else None

    # Exporta a tabela de resultados de todos os conjuntos ajustados.
    def export_summary(self):
        valid_group_ids = {g['id'] for g in self.analyzer.groups} | set(self.imported_sets)
        valid = [(gid, entry) for gid, entry in self.saved_fits.items()
                 if gid in valid_group_ids and entry['context'] == self._context_key()]
        if not valid:
            QtWidgets.QMessageBox.information(
                self, 'Resumo de fits', 'Ainda não há fits válidos nesta RUN.')
            return
        filename, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, 'Salvar resumo de fits',
            str((self.analyzer.path.parent if self.analyzer.path else Path.cwd()) / 'resumo_fits_yb.csv'),
            'CSV (*.csv)')
        if not filename:
            return
        outfile = Path(filename)
        if outfile.suffix.lower() != '.csv':
            outfile = outfile.with_suffix('.csv')
        fieldnames = ['run', 'heat_pulse_duration_ms', 'heat_pulse_voltage_V', 'nome', 'nu0_mhz', 'sigma_trans_mhz', 'T_trans_K',
                      'delta_omega_trans_mhz', 'v_trans_m_s', 'doppler_transversal',
                      'gamma_trans_mhz', 'gamma_long_mhz', 'perfil',
                      'sigma_long_mhz', 'T_long_K', 'delta_omega_mhz',
                      'v_cm_m_s', 'A_trans', 'A_long', 'C_trans', 'C_long',
                      'R2_trans', 'R2_long', 'success', 'alerta']
        try:
            with outfile.open('w', newline='', encoding='utf-8-sig') as fp:
                w = csv.DictWriter(fp, fieldnames=fieldnames)
                w.writeheader()
                for gid, entry in valid:
                    result = entry['result']
                    row = {'nome': entry['nome'], **result.params,
                           'run': self._run_for_group(gid), **self._heat_for_group(gid),
                           'R2_trans': result.r2_transversal,
                           'R2_long': result.r2_longitudinal,
                           'success': result.success, 'alerta': result.alerta}
                    w.writerow({nm: row.get(nm) for nm in fieldnames})
        except OSError as exc:
            QtWidgets.QMessageBox.warning(self, 'Erro ao exportar', str(exc))
            return
        self.lbl_status.setText(f'Resumo de {len(valid)} fits salvo: {outfile.name}')

    # Exporta o resultado de fit como figura PNG com parâmetros.
    def export_image(self):
        if self.result is None or self.x is None:
            QtWidgets.QMessageBox.information(self, 'Exportar imagem', 'Execute um fit antes de exportar.')
            return
        a = self.analyzer
        gid = self.group_combo.currentData()
        external = self.imported_sets.get(gid)
        group = next((g for g in a.groups if g['id'] == gid), None)
        if external is not None:
            # Nunca atribuir um conjunto externo à RUN que estiver aberta.
            origin = Path(external.origem.split('::', 1)[0])
            source = external.arquivo_run or origin.stem or 'Conjunto importado'
            name = external.nome
            direction = external.sentido_modulacao
            folder = origin.parent if origin.is_absolute() else Path.cwd()
        else:
            source = a.path.stem if a.path else 'Yb'
            name = group['nome'] if group is not None else self.group_combo.currentText()
            direction = group.get('sentido_modulacao', 'desconhecido') if group is not None else 'desconhecido'
            folder = a.path.parent if a.path else Path.cwd()
        default = fit_image_filename(source, name, self.result.params.get('perfil', 'gaussiana'))
        filename, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, 'Salvar fit e parâmetros como imagem', str(folder / default), 'PNG (*.png)')
        if not filename:
            return
        path = Path(filename).with_suffix('.png')
        try:
            export_fit_image(path, self.x, self.y_long, self.y_trans, self.result,
                             source=source, group=name, direction=direction,
                             mirrored=self.btn_mirror_preview.isChecked(), heat=self._heat_for_group(gid))
        except (OSError, ValueError, RuntimeError, ImportError) as exc:
            QtWidgets.QMessageBox.warning(self, 'Erro ao exportar imagem', str(exc))
            return
        self.lbl_status.setText(f'Imagem do fit salva: {path.name} (300 dpi).')

    # Exporta as curvas e os parâmetros do ajuste efetivo, não da prévia.
    def export(self):
        if self.result is None or self.x is None:
            QtWidgets.QMessageBox.information(
                self, 'Exportar fit', 'Execute um fit antes de exportar.')
            return
        filename, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, 'Salvar resultado do fit',
            str((self.analyzer.path.parent if self.analyzer.path else Path.cwd()) / 'fit_yb.csv'),
            'CSV (*.csv)')
        if not filename:
            return
        path = Path(filename)
        if path.suffix.lower() != '.csv':
            path = path.with_suffix('.csv')
        gid = self.group_combo.currentData()
        heat = self._heat_for_group(gid)
        run_name = self._run_for_group(gid)
        try:
            with path.open('w', newline='', encoding='utf-8') as fp:
                wr = csv.writer(fp)
                wr.writerow(['frequencia_FP_relativa_MHz', 'OD_longitudinal',
                             'OD_transversal', 'ajuste_longitudinal', 'ajuste_transversal',
                             'run', *heat])
                for row in zip(self.x, self.y_long, self.y_trans,
                               self.result.curva_longitudinal,
                               self.result.curva_transversal):
                    wr.writerow((*row, run_name, *heat.values()))
            peaks = self.result.params.get('picos_transversais', [])
            if peaks:
                peaks_path = path.with_name(path.stem + '_picos_transversais.csv')
                with peaks_path.open('w', newline='', encoding='utf-8-sig') as fp:
                    wr = csv.DictWriter(fp, fieldnames=[
                        'pico', 'perfil', 'centro_mhz', 'sigma_mhz', 'gamma_mhz',
                        'temperatura_equivalente_k', 'amplitude', 'run', *heat])
                    wr.writeheader()
                    wr.writerows({**peak, 'run': run_name, **heat} for peak in peaks)
            metadata = {
                'run': run_name,
                **heat,
                'conjunto': self.group_combo.currentText(),
                'referencia_FP_MHz': self.analyzer.det_reference.value(),
                'polaridade_FP': self.analyzer.det_polarity.currentText(),
                'modelo_espelhado_em_torno_nu0': self.btn_mirror_preview.isChecked(),
                'parametros': self.result.params,
                'origem_conjunto_importado': (self.imported_sets[self.group_combo.currentData()].origem
                    if self.group_combo.currentData() in self.imported_sets else None),
                'r2_longitudinal': self.result.r2_longitudinal,
                'r2_transversal': self.result.r2_transversal,
                'sucesso': self.result.success,
                'alertas': self.result.alerta,
            }
            path.with_suffix('.json').write_text(
                json.dumps(metadata, indent=2, ensure_ascii=False), encoding='utf-8')
        except OSError as exc:
            QtWidgets.QMessageBox.warning(self, 'Erro ao exportar', str(exc))
            return
        self.lbl_status.setText(f'Exportado: {path.name} e {path.with_suffix(".json").name}')


# ============================================================================
# Página de crescimento da matriz
# ============================================================================

# Importação independente do crescimento da matriz.


# Ferramenta independente de leitura e visualização do crescimento da matriz.
class MatrixTab(QtWidgets.QWidget):
    # Monta gráfico do canal YbLong e painel de metadados da matriz.
    def __init__(self):
        super().__init__()
        self.run = None
        layout = QtWidgets.QVBoxLayout(self)
        row = QtWidgets.QHBoxLayout()
        self.open_button = QtWidgets.QPushButton('Abrir RUN de matriz...')
        self.open_button.clicked.connect(self.open_run)
        row.addWidget(self.open_button)
        self.info = QtWidgets.QLabel('Nenhuma matriz aberta')
        self.info.setWordWrap(True)
        row.addWidget(self.info, 1)
        layout.addLayout(row)
        splitter = QtWidgets.QSplitter()
        layout.addWidget(splitter, 1)
        self.plot = pg.PlotWidget(title='Crescimento da matriz — YbLong')
        self.plot.setLabel('bottom', 'Tempo', units='s')
        self.plot.setLabel('left', 'YbLong', units='V')
        self.plot.showGrid(x=True, y=True, alpha=.2)
        self.curve = self.plot.plot(pen=pg.mkPen((255,214,62), width=1.5), autoDownsample=True)
        splitter.addWidget(self.plot)
        panel = QtWidgets.QWidget()
        side = QtWidgets.QVBoxLayout(panel)
        self.header = QtWidgets.QPlainTextEdit()
        self.header.setReadOnly(True)
        side.addWidget(self.header)
        copy = QtWidgets.QPushButton('Copiar parâmetros')
        copy.clicked.connect(lambda: QtWidgets.QApplication.clipboard().setText(self.header.toPlainText()))
        side.addWidget(copy)
        splitter.addWidget(panel)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)

    # Carrega RUN de matriz, verifica avisos de escala temporal e apresenta dados e cabeçalho.
    def open_run(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, 'Abrir matriz', str(self.run.path.parent if self.run else Path.cwd()), 'RUN (*.txt *.dat *.tsv);;Todos (*)')
        if not path:
            return
        try:
            run = load_matrix_run(path, kind='matrix')
            if run.warnings:
                mb = QtWidgets.QMessageBox
                buttons = mb.StandardButton if hasattr(mb, 'StandardButton') else mb
                answer = mb.question(self, 'Conferir escala temporal', '\n'.join(run.warnings) + '\n\nAbrir mesmo assim?', buttons.Yes | buttons.No, buttons.No)
                if answer != buttons.Yes:
                    return
            y = run.column('YbLong')
        except (OSError, ValueError, IndexError) as exc:
            QtWidgets.QMessageBox.warning(self, 'Erro ao importar matriz', str(exc))
            return
        self.run = run
        self.curve.setData(run.t, y)
        self.plot.enableAutoRange()
        self.info.setText(f'{run.path.name} | {len(run.t)} amostras | Δt = {run.dt:g} s | último ponto = {run.t[-1]:g} s')
        sections = {'Gás': [], 'Ablação': [], 'Matriz': [], 'Pulso de aquecimento': [], 'Outros': []}
        for k, v in run.header.items():
            norm = key(k)
            group = ('Gás' if 'gas' in norm or norm == 'ne ou h2' else 'Ablação' if 'ablation' in norm or 'substrat' in norm or 'abla' in norm else 'Matriz' if 'matriz' in norm or 'matrix' in norm else 'Pulso de aquecimento' if 'heat pulse' in norm else 'Outros')
            sections[group].append(f'{k}: {v}')
        self.header.setPlainText('\n\n'.join(name.upper()+'\n'+'\n'.join(values) for name, values in sections.items() if values))


# ============================================================================
# Janela de análise experimental, controles e integração das etapas
# ============================================================================

# YB_FP_MEDIA_RUN_INTEIRA_V1
# Interface Yb: Airy global + baseline + OD + multiplas varreduras em MHz.
#
# Uso: python studio.py --legacy             # abre a interface de comparação
#      python studio.py --legacy RUN_02819.txt # abre diretamente a RUN informada
# Dependencias: numpy, scipy, pyqtgraph, PyQt5/PyQt6 ou PySide6.

# YB_SPIN_BUTTONS_FIX_20261114
# YB_UI_V2_PATCH

# Indices de coluna (comecam em zero).
COL_LONG = 0      # YbLong
COL_FP = 1        # FPYb
COL_TRANS = 2     # YbTrans
COL_MOD = 5       # Modulation
RATE_FALLBACK = 2e6

COLOR_LONG = (255, 214, 62)
COLOR_TRANS = (255, 97, 187)
COLOR_FP = (35, 219, 228)
COLOR_FIT = (255, 82, 82)
COLOR_BASE = (100, 240, 145)
COLORS_GROUP = [
    (255, 195, 45), (80, 170, 255), (186, 116, 225),
    (77, 208, 142), (253, 120, 92), (110, 213, 227),
    (230, 112, 171), (195, 200, 96),
]
CHECKED = QtCore.Qt.CheckState.Checked if hasattr(QtCore.Qt, 'CheckState') else QtCore.Qt.Checked
UNCHECKED = QtCore.Qt.CheckState.Unchecked if hasattr(QtCore.Qt, 'CheckState') else QtCore.Qt.Unchecked
ITEM_CHECKABLE = (QtCore.Qt.ItemFlag.ItemIsUserCheckable if hasattr(QtCore.Qt, 'ItemFlag')
                  else QtCore.Qt.ItemIsUserCheckable)


def load_run(path):
    """Identifica cabecalho e taxa de aquisicao a partir do arquivo RUN."""
    path = Path(path)
    header = []
    skiprows = None
    with open(path, 'r', encoding='latin-1') as handle:
        for i, line in enumerate(handle):
            header.append(line)
            if 'YbLong' in line and 'FPYb' in line and 'YbTrans' in line:
                skiprows = i + 1
                break
    if skiprows is None:
        raise ValueError('Cabecalho YbLong / FPYb / YbTrans nao encontrado.')
    header_text = ''.join(header)
    match = re.search(
        r'Acquisition Rate Analog Chanels\s*\(Hz\)\s*:\s*([\d.eE+\-]+)',
        header_text)
    rate = float(match.group(1)) if match else RATE_FALLBACK
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError('Taxa de aquisicao invalida.')
    data = np.loadtxt(path, delimiter='\t', skiprows=skiprows,
                      dtype=float, encoding='latin-1')
    if data.ndim != 2 or data.shape[1] <= COL_MOD:
        raise ValueError('Arquivo precisa de pelo menos seis colunas numericas.')
    t = np.arange(len(data), dtype=float) / rate
    return t, data, rate


# ===== INÍCIO: ESTILO E SETAS INCORPORADOS (YB_GUI_UNIFICADO_V1) =====
# Tema escuro da janela de análise.


DARK_QSS = """
QMainWindow, QWidget, QDialog { background-color: #101725; color: #DCE6F5; }
QLabel { color: #DCE6F5; background-color: transparent; }
QLabel#pageTitle { font-size: 19px; font-weight: 750; color: #EAF3FF; }
QLabel#pageSubtitle { font-size: 11px; color: #A4B4CD; }
QLabel#simDerived { color: #78C9E7; font-weight: 600; padding: 3px 0px; }
QLabel#simExplanation { color: #BBC9DC; line-height: 1.3; }
QFrame#simSide { background-color: #192538; border: 1px solid #29374D; border-radius: 11px; }
QGroupBox { border: 1px solid #334158; border-radius: 8px; margin-top: 13px;
            padding: 11px 8px 8px 8px; background-color: #172132;
            font-weight: 600; color: #ECF2FD; }
QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0px 5px; }
QPushButton, QToolButton { color: #DDEAF9; border: 1px solid #3B4B66;
    background-color: #26334B; border-radius: 6px; padding: 6px 10px;
    min-height: 20px; }
QPushButton:hover, QToolButton:hover { background-color: #344660; border-color: #6A86AD; }
QPushButton:pressed { background-color: #19263D; }
QPushButton:disabled { color: #78869E; background-color: #222D40; }
QLineEdit, QDoubleSpinBox, QSpinBox, QComboBox { background-color: #0F1B2C;
    color: #E8F3FF; border: 1px solid #3D516E; border-radius: 5px;
    padding: 5px 7px; selection-background-color: #337CB6; }
QLineEdit:focus, QDoubleSpinBox:focus, QSpinBox:focus, QComboBox:focus { border-color: #52BBDC; }
QCheckBox { spacing: 6px; color: #DDE6F4; }
QCheckBox::indicator { width: 15px; height: 15px; }
QTabWidget::pane { border: 1px solid #29374B; border-radius: 7px; background: #101725; }
QTabBar::tab { color: #9CAFC9; background: #192338; padding: 9px 15px;
                margin-right: 3px; border: 1px solid #29364C;
                border-top-left-radius: 7px; border-top-right-radius: 7px; }
QTabBar::tab:selected { color: #F2F7FD; background: #273F56;
    border-bottom: 2px solid #58C8E9; }
QTabBar::tab:hover:!selected { color: #E8F0F8; background: #28354A; }
QTabBar::tab:disabled { color: #63738A; background: #152033; }
QToolBar { spacing: 8px; border: none; background: #162135;
    padding: 5px 8px; }
QStatusBar { background: #162135; color: #B7C6D9; }
QTableWidget, QListWidget, QTreeWidget { background: #132033; color: #DCEAF9;
    border: 1px solid #32405A; gridline-color: #30415A; alternate-background-color: #1C2B41; }
QHeaderView::section { background: #223149; color: #E3EBF7;
    border: none; border-right: 1px solid #36485F; padding: 6px; }
QSplitter::handle { background-color: #29384E; }
QSplitter::handle:hover { background-color: #56BEDF; }
QScrollArea { border: none; background-color: #101725; }
QToolTip { color: #FFFFFF; background: #283E57; border: 1px solid #6A87A7; }
/* Faixas compactas de resultados, acima dos gráficos. */
QFrame#ybResultStrip { background-color: #182437; border: 1px solid #33455F;
    border-radius: 8px; }
QFrame#ybMetric { background-color: #1D2B40; border: 1px solid #2A3C54;
    border-radius: 5px; }
QLabel#ybResultHeading { font-size: 12px; font-weight: 700; color: #E8F3FF; }
QLabel#ybMetricTitle { font-size: 10px; font-weight: 600; color: #9FB5D1; }
QLabel#ybMetricValue { font-size: 18px; font-weight: 700; color: #F2F8FF; }
QLabel#ybFitState { color: #B8C7D9; font-weight: 650; font-size: 11px; }
QLabel#ybFitState[fitState="ok"] { color: #79D7B5; }
QLabel#ybFitState[fitState="warn"] { color: #F3C77C; }
QLabel#ybFitState[fitState="error"] { color: #F4A3AA; }
QLabel#ybFitAlert { color: #ECC78C; font-size: 11px; }
QPushButton#ybDetailsButton { padding: 4px 10px; min-height: 18px; }
"""


# Aplica tema base e paleta dos gráficos PyQtGraph.
def apply_dark_theme(app):
    pg.setConfigOption("background", "#101725")
    pg.setConfigOption("foreground", "#BECDE2")
    app.setStyleSheet(DARK_QSS)


# Setas confiáveis incorporadas à interface do Software Yb.
#
# Em alguns temas Qt/Windows, os subcontroles nativos de QSpinBox e
# QDoubleSpinBox são desenhados, mas têm áreas de clique incorretas.
#
# Este código incorporado troca SOMENTE as setas nativas por dois QToolButton reais,
# conectados a stepUp()/stepDown(). O campo continua sendo o QSpinBox
# original: todas as ligações valueChanged, limites e validações permanecem.
#
# Uso após construir Analyzer:
#     install_spinbox_arrows(window)


BUTTON_CSS = """
QToolButton {
    color: #E4F1FF;
    background-color: #223148;
    border: 1px solid #3C526E;
    border-radius: 3px;
    padding: 0;
    margin: 0;
    min-width: 0;
    min-height: 0;
    font-size: 11px;
}
QToolButton:hover {
    background-color: #375675;
    border-color: #62C5E7;
}
QToolButton:pressed {
    background-color: #1C7197;
    border-color: #67D9FC;
}
QToolButton:disabled {
    color: #6F7E94;
    background-color: #1B283B;
    border-color: #344258;
}
"""


def _qt_enum(enum_class, name):
    """Obtém enums tanto no Qt5 quanto no Qt6."""
    nested = getattr(QtCore.Qt, enum_class, QtCore.Qt)
    return getattr(nested, name)


class _SpinButtons(QtCore.QObject):
    """Mantém dois QToolButtons clicáveis sobre a lateral de um spin box."""

    # Inicializa dados/estado e constrói os widgets; cada etapa compartilha o estado da aquisição.
    def __init__(self, spin):
        super().__init__(spin)
        self.spin = spin

        no_buttons = (QtWidgets.QAbstractSpinBox.ButtonSymbols.NoButtons
                      if hasattr(QtWidgets.QAbstractSpinBox, "ButtonSymbols")
                      else QtWidgets.QAbstractSpinBox.NoButtons)
        spin.setButtonSymbols(no_buttons)

        # Como não existem mais setas nativas, reserva um espaço no texto.
        editor = spin.findChild(QtWidgets.QLineEdit)
        if editor is not None:
            margins = editor.textMargins()
            editor.setTextMargins(margins.left(), margins.top(), 29, margins.bottom())

        self.up = QtWidgets.QToolButton(spin)
        self.down = QtWidgets.QToolButton(spin)
        for button, arrow in (
            (self.up, _qt_enum("ArrowType", "UpArrow")),
            (self.down, _qt_enum("ArrowType", "DownArrow")),
        ):
            button.setArrowType(arrow)
            button.setFocusPolicy(_qt_enum("FocusPolicy", "NoFocus"))
            button.setCursor(_qt_enum("CursorShape", "PointingHandCursor"))
            button.setStyleSheet(BUTTON_CSS)
            button.setMinimumSize(0, 0)
            button.setToolTip("Clique para alterar o valor")
            button.setAutoRepeat(True)
            button.setAutoRepeatDelay(360)
            button.setAutoRepeatInterval(65)

        self.up.clicked.connect(spin.stepUp)
        self.down.clicked.connect(spin.stepDown)
        spin.installEventFilter(self)
        self._position()

    def _position(self):
        """Reposiciona as setas quando o tamanho do campo muda."""
        rect = self.spin.rect()
        margin = 3
        width = 25
        x = max(0, rect.width() - width - margin)
        usable_height = max(2, rect.height() - 2 * margin)
        upper_height = usable_height // 2
        self.up.setGeometry(x, margin, width, upper_height)
        self.down.setGeometry(x, margin + upper_height, width,
                              usable_height - upper_height)
        self.up.raise_()
        self.down.raise_()
        self.up.show()
        self.down.show()

    # Reposiciona os botões numéricos quando o campo é exibido ou redimensionado.
    def eventFilter(self, obj, event):
        if obj is self.spin:
            etype = event.type()
            qevent = QtCore.QEvent
            resize = qevent.Type.Resize if hasattr(qevent, "Type") else qevent.Resize
            show = qevent.Type.Show if hasattr(qevent, "Type") else qevent.Show
            style = qevent.Type.StyleChange if hasattr(qevent, "Type") else qevent.StyleChange
            if etype in (resize, show, style):
                self._position()
        return False


def install_spinbox_arrows(root):
    """Instala as setas em TODOS os QSpinBox/QDoubleSpinBox da janela.

    Não modifica o modelo, os valores iniciais ou os sinais valueChanged.
    Pode ser chamada novamente sem criar botões duplicados.
    """
    found = root.findChildren(QtWidgets.QAbstractSpinBox)
    simulation = getattr(root, "tab_simulacao", None)
    shadow_names = ("sigma_t", "sigma_l", "dw_l", "amplitude_t")
    shadow_ids = {id(getattr(simulation, name)) for name in shadow_names
                  if simulation is not None and hasattr(simulation, name)}
    count = 0
    for spin in found:
        if spin.property("yb_slider_only"):
            continue
        if getattr(spin, "_yb_reliable_buttons", None) is not None:
            continue
        # Instalar inclusive em abas que ainda não foram abertas.
        if id(spin) in shadow_ids:
            continue
        spin._yb_reliable_buttons = _SpinButtons(spin)
        count += 1
    return count

# ===== FIM: ESTILO E SETAS INCORPORADOS =====


def _make_fit_metric(parent_layout, title, placeholder='—'):
    """Cria um indicador compacto e devolve seu QLabel numérico."""
    card = QtWidgets.QFrame()
    card.setObjectName('ybMetric')
    box = QtWidgets.QVBoxLayout(card)
    box.setContentsMargins(9, 4, 9, 4)
    box.setSpacing(1)
    label = QtWidgets.QLabel(title)
    label.setObjectName('ybMetricTitle')
    val = QtWidgets.QLabel(placeholder)
    val.setObjectName('ybMetricValue')
    val.setMinimumWidth(80)
    label.setToolTip(title)
    box.addWidget(label)
    box.addWidget(val)
    parent_layout.addWidget(card, 1)
    return val


# Atualiza texto e propriedade de estilo do indicador de estado.
def _set_result_state(label, state, text):
    label.setText(text)
    label.setProperty('fitState', state)
    label.style().unpolish(label)
    label.style().polish(label)


def confirmar_sim_nao(parent, titulo, mensagem):
    """Confirmação com botões em português, independente do idioma do Qt/Windows."""
    caixa = QtWidgets.QMessageBox(parent)
    caixa.setWindowTitle(titulo)
    caixa.setText(mensagem)
    mb = QtWidgets.QMessageBox
    icon = mb.Icon.Question if hasattr(mb, 'Icon') else mb.Question
    yes_role = mb.ButtonRole.YesRole if hasattr(mb, 'ButtonRole') else mb.YesRole
    no_role = mb.ButtonRole.NoRole if hasattr(mb, 'ButtonRole') else mb.NoRole
    caixa.setIcon(icon)
    sim = caixa.addButton('Sim', yes_role)
    nao = caixa.addButton('Não', no_role)
    caixa.setDefaultButton(nao)
    caixa.exec() if hasattr(caixa, 'exec') else caixa.exec_()
    return caixa.clickedButton() is sim


# Janela que coordena aquisição, calibração, baseline, OD, conjuntos e páginas de análise.
class Analyzer(QtWidgets.QMainWindow):
    # Inicializa dados/estado e constrói os widgets; cada etapa compartilha o estado da aquisição.
    def __init__(self, path=None):
        super().__init__()
        self.path = Path(path) if path is not None else None
        self.has_run = self.path is not None
        self.heat = heat_metadata(self.path)
        if self.has_run:
            self.t, self.data, self.rate = load_run(self.path)
        else:
            # Estado inicial vazio: NENHUMA aquisicao e carregada, nem mesmo
            # um arquivo de demonstracao. As abas dependentes da RUN ficam
            # inativas ate o usuario clicar em Abrir RUN.
            self.rate = RATE_FALLBACK
            self.t = np.arange(1024, dtype=float) / self.rate
            self.data = np.zeros((1024, max(COL_MOD, COL_TRANS, COL_FP, COL_LONG) + 1))
        self.result = None
        self.fit_bounds = None
        self.freq_full = np.full(len(self.t), np.nan)
        self._syncing_regions = False
        self._syncing_od_regions = False
        self.manual_fp_indices = []  # amostras da RUN atual, nao indices locais
        # Eixo relativo: a origem atomica (174Yb) ainda NAO foi identificada.
        self.setWindowTitle('Yb Studio | Simulacao e analise espectroscopica')
        pg.setConfigOptions(antialias=False)

        # Abas independentes: o intervalo de baseline so muda quando o usuario
        # escolhe explicitamente transferir a regiao selecionada de novo.
        self.tabs = QtWidgets.QTabWidget(self)
        self.setCentralWidget(self.tabs)

        # A barra de arquivos fica visivel em qualquer aba.
        self.file_toolbar = QtWidgets.QToolBar('Arquivo RUN', self)
        self.file_toolbar.setMovable(False)
        self.addToolBar(self.file_toolbar)
        self.btn_open_run = QtWidgets.QPushButton('Abrir RUN...')
        self.btn_open_run.setToolTip('Escolher outro arquivo de aquisicao (.txt/.dat/.tsv)')
        self.btn_open_run.clicked.connect(self.open_run_dialog)
        self.file_toolbar.addWidget(self.btn_open_run)
        self.file_toolbar.addSeparator()
        self.lbl_run = QtWidgets.QLabel()
        self.lbl_run.setMinimumWidth(160)
        self.file_toolbar.addWidget(self.lbl_run)
        self._update_run_display()

        self.tab_signals = QtWidgets.QWidget()
        self.tabs.addTab(self.tab_signals, 'Dados e ajuste de Airy')
        layout = QtWidgets.QVBoxLayout(self.tab_signals)

        controls = QtWidgets.QHBoxLayout()
        layout.addLayout(controls)
        self.chk_long = QtWidgets.QCheckBox('Exibir longitudinal (coluna 0)')
        self.chk_trans = QtWidgets.QCheckBox('Exibir transversal (coluna 2)')
        self.chk_long.setChecked(True)
        self.chk_trans.setChecked(True)
        controls.addWidget(self.chk_long)
        controls.addWidget(self.chk_trans)
        controls.addSpacing(12)

        controls.addWidget(QtWidgets.QLabel('FSR de referencia (MHz):'))
        self.spin_fsr = QtWidgets.QDoubleSpinBox()
        self.spin_fsr.setRange(1, 100000)
        self.spin_fsr.setDecimals(1)
        self.spin_fsr.setValue(FSR_MHZ)
        self.spin_fsr.setSingleStep(10)
        controls.addWidget(self.spin_fsr)
        self.spin_n = QtWidgets.QSpinBox()
        self.spin_n.setRange(2, 50)
        self.spin_n.setValue(5)
        self.spin_n.setToolTip('Numero de intervalos FSR na excursao completa da rampa. '
                               'Quatro FSR nao significam necessariamente quatro picos.')
        self.spin_n.hide()  # estimado automaticamente na media
        self.chk_manual_fp = QtWidgets.QCheckBox('Picos manuais')
        self.chk_manual_fp.setToolTip('Marque e clique em pelo menos 4 picos da familia principal '
                                     'no grafico do FP; prefira varias rampas.')
        self.chk_manual_fp.hide()  # nao usado no fit por media
        self.btn_clear_fp_manual = QtWidgets.QPushButton('Limpar picos')
        self.btn_clear_fp_manual.clicked.connect(self.clear_manual_fp_peaks)
        self.btn_clear_fp_manual.hide()
        controls.addStretch(1)

        self.btn_fit = QtWidgets.QPushButton('Calibrar FP (RUN inteira)')
        self.btn_fit.setToolTip('Ajusta as medias das rampas em toda a aquisicao, sem depender do intervalo das APDs.')
        controls.addWidget(self.btn_fit)
        self.btn_fp_average = QtWidgets.QPushButton('Ver FP médio')
        self.btn_fp_average.setToolTip('Exibe as médias de subida e descida com seus ajustes de Airy.')
        self.btn_fp_average.clicked.connect(self.show_fp_average)
        controls.addWidget(self.btn_fp_average)
        self.btn_baseline = QtWidgets.QPushButton('Analisar baseline da regiao >>')
        controls.addWidget(self.btn_baseline)
        self.btn_export_raw = QtWidgets.QPushButton('Exportar PNG 300 dpi')
        self.btn_export_raw.clicked.connect(self.export_raw_image)
        controls.addWidget(self.btn_export_raw)
        self.btn_print_raw = QtWidgets.QPushButton('Print da aba')
        self.btn_print_raw.clicked.connect(self.export_raw_print)
        controls.addWidget(self.btn_print_raw)

        self.lbl = QtWidgets.QLabel(
            'FP calibrado com toda a RUN; a regiao azul seleciona somente o intervalo das APDs.')
        self.lbl.setWordWrap(True)
        self.lbl.setObjectName('pageSubtitle')
        self.lbl.setToolTip('O FP usa a RUN inteira; a seleção azul pertence somente às APDs.')
        layout.addWidget(self.lbl)

        # Resultados visíveis no topo; detalhes extensos ficam num diálogo.
        self.fp_summary = QtWidgets.QFrame()
        self.fp_summary.setObjectName('ybResultStrip')
        summary_layout = QtWidgets.QVBoxLayout(self.fp_summary)
        summary_layout.setContentsMargins(8, 6, 8, 6)
        summary_layout.setSpacing(4)
        summary_header = QtWidgets.QHBoxLayout()
        summary_header.setSpacing(8)
        heading = QtWidgets.QLabel('RESULTADO · FABRY–PEROT')
        heading.setObjectName('ybResultHeading')
        summary_header.addWidget(heading)
        self.fp_state = QtWidgets.QLabel('Aguardando calibração')
        self.fp_state.setObjectName('ybFitState')
        summary_header.addWidget(self.fp_state)
        summary_header.addStretch(1)
        self.btn_fp_details = QtWidgets.QPushButton('Ver detalhes')
        self.btn_fp_details.setObjectName('ybDetailsButton')
        self.btn_fp_details.setEnabled(False)
        self.btn_fp_details.clicked.connect(self.show_fp_result_details)
        summary_header.addWidget(self.btn_fp_details)
        summary_layout.addLayout(summary_header)
        metric_row = QtWidgets.QHBoxLayout()
        metric_row.setSpacing(6)
        self.fp_metrics = {
            name: _make_fit_metric(metric_row, title)
            for name, title in (
                ('r2', 'R² · picos principais'),
                ('rms', 'RMS dos centros'),
                ('finesse', 'Finesse efetiva'),
                ('fsrs', 'FSR por rampa'),
                ('ramps', 'Rampas ↑ / ↓'),
                ('modf', 'Modulação medida'),
            )
        }
        summary_layout.addLayout(metric_row)
        self.fp_export_info = QtWidgets.QLabel((self.path.name if self.path else 'Sem RUN') + ' | ' + heat_label(self.heat))
        self.fp_export_info.setWordWrap(True)
        summary_layout.addWidget(self.fp_export_info)
        self.fp_alert = QtWidgets.QLabel('')
        self.fp_alert.setObjectName('ybFitAlert')
        self.fp_alert.setWordWrap(False)
        self.fp_alert.setVisible(False)
        summary_layout.addWidget(self.fp_alert)
        layout.addWidget(self.fp_summary)
        self._fp_result_detail_text = ''

        # O intervalo da nova RUN pode ser editado diretamente em milissegundos.
        # Os mesmos valores acompanham a regiao azul dos panoramas superiores.
        time_controls = QtWidgets.QHBoxLayout()
        layout.addLayout(time_controls)
        time_controls.addWidget(QtWidgets.QLabel('Intervalo da RUN:'))
        self.spin_time_start = QtWidgets.QDoubleSpinBox()
        self.spin_time_end = QtWidgets.QDoubleSpinBox()
        for spin in (self.spin_time_start, self.spin_time_end):
            spin.setDecimals(6)
            spin.setSingleStep(0.05)
            spin.setSuffix(' ms')
            spin.setKeyboardTracking(False)
            spin.setMinimumWidth(130)
        time_controls.addWidget(QtWidgets.QLabel('Inicio:'))
        time_controls.addWidget(self.spin_time_start)
        time_controls.addWidget(QtWidgets.QLabel('Fim:'))
        time_controls.addWidget(self.spin_time_end)
        self.btn_apply_time = QtWidgets.QPushButton('Aplicar intervalo')
        self.btn_full_time = QtWidgets.QPushButton('Usar RUN inteira')
        time_controls.addWidget(self.btn_apply_time)
        time_controls.addWidget(self.btn_full_time)
        time_controls.addStretch(1)
        self.btn_apply_time.clicked.connect(self.apply_time_interval)
        self.btn_full_time.clicked.connect(self.select_entire_run)

        # Cada painel tem seu proprio eixo Y. A area de rolagem impede que os
        # graficos fiquem espremidos ao adicionar o segundo canal de APD.
        self.win = pg.GraphicsLayoutWidget()
        self.win.setMinimumHeight(900)
        self.data_scroll = QtWidgets.QScrollArea()
        self.data_scroll.setWidgetResizable(True)
        self.data_scroll.setWidget(self.win)
        layout.addWidget(self.data_scroll, stretch=1)
        self.kw = dict(autoDownsample=True, downsampleMethod='peak', clipToView=True)

        # Dois panoramas completos LADO A LADO, sem sobreposicao de sinais.
        # A selecao de tempo pode ser arrastada em qualquer um dos dois.
        self.p_full_long = self.win.addPlot(
            row=0, col=0, title='APD longitudinal - aquisicao completa')
        self.p_full_long.setLabel('left', 'Longitudinal', units='V')
        self.c_long_full = self.p_full_long.plot(
            self.t, self.data[:, COL_LONG],
            pen=pg.mkPen(COLOR_LONG, width=1), **self.kw)

        self.p_full_trans = self.win.addPlot(
            row=0, col=1, title='APD transversal - aquisicao completa')
        self.p_full_trans.setLabel('left', 'Transversal', units='V')
        self.c_trans_full = self.p_full_trans.plot(
            self.t, self.data[:, COL_TRANS],
            pen=pg.mkPen(COLOR_TRANS, width=1), **self.kw)
        self.p_full_trans.setXLink(self.p_full_long)

        end = float(self.t[-1])
        selected = (.00037, .00124) if end >= .0013 else (.08 * end, .80 * end)
        self.region_long = pg.LinearRegionItem(
            selected, brush=pg.mkBrush(100, 120, 255, 25))
        self.region_trans = pg.LinearRegionItem(
            selected, brush=pg.mkBrush(100, 120, 255, 25))
        self.p_full_long.addItem(self.region_long)
        self.p_full_trans.addItem(self.region_trans)
        self.region = self.region_long   # compatibilidade com codigo anterior
        self._configure_time_inputs(selected)

        # Paineis separados, com a MESMA selecao de tempo e eixos Y independentes.
        self.p_long = self.win.addPlot(
            row=1, col=0, title='APD longitudinal - regiao selecionada')
        self.p_long.setLabel('left', 'Longitudinal', units='V')
        self.c_long = self.p_long.plot(pen=pg.mkPen(COLOR_LONG), **self.kw)

        self.p_trans = self.win.addPlot(
            row=1, col=1, title='APD transversal - regiao selecionada')
        self.p_trans.setLabel('left', 'Transversal', units='V')
        self.c_trans = self.p_trans.plot(pen=pg.mkPen(COLOR_TRANS), **self.kw)
        self.p_trans.setXLink(self.p_long)

        self.p_fp = self.win.addPlot(
            row=2, col=0, title='Fabry-Perot - Airy global (modos principais)')
        self.p_fp.setLabel('left', 'FP', units='V')
        self.c_fp = self.p_fp.plot(pen=pg.mkPen(COLOR_FP), **self.kw)
        self.c_fp_fit = self.p_fp.plot(
            pen=pg.mkPen(COLOR_FIT, width=2), connect='finite')
        self.c_main = self.p_fp.plot(
            pen=None, symbol='o', symbolSize=7, symbolPen=pg.mkPen('k'),
            symbolBrush=pg.mkBrush(COLOR_LONG))
        # X magenta: picos escolhidos manualmente, nao sao os amarelos automaticos.
        self.c_fp_manual = self.p_fp.plot(
            pen=None, symbol='x', symbolSize=16,
            symbolPen=pg.mkPen((255, 130, 255), width=2.5))
        self.p_fp.scene().sigMouseClicked.connect(self._on_fp_manual_click)

        self.p_mod = self.win.addPlot(
            row=2, col=1, title='Modulacao do laser')
        self.p_mod.setLabel('left', 'Modulacao', units='V')
        self.c_mod = self.p_mod.plot(pen=pg.mkPen((75, 230, 115)), **self.kw)
        self.c_mod_fit = self.p_mod.plot(
            pen=pg.mkPen(COLOR_FIT, width=2), **self.kw)

        # Os quatro graficos de regiao compartilham o mesmo eixo temporal.
        # Os sinais de APD ficam em paineis distintos e com eixos Y independentes.
        self.p_fp.setXLink(self.p_long)
        self.p_mod.setXLink(self.p_long)
        for plot in (self.p_full_long, self.p_full_trans, self.p_long, self.p_trans, self.p_fp, self.p_mod):
            plot.setMinimumHeight(280)
            plot.showGrid(x=True, y=True, alpha=.12)

        self._create_baseline_tab()
        self._create_od_tab()
        self._create_detuning_tab()
        # Simulacao teorica independente da RUN, sem ajuste de dados experimentais.
        self.tab_simulacao = SimulacaoYbTab()
        self.tabs.insertTab(0, self.tab_simulacao, '★ Simulacao interativa')
        # Ajuste espectral como nova etapa: não altera a aba de simulação.
        self.tab_fit_yb = FitYbTab(self)
        self.tabs.addTab(self.tab_fit_yb, 'Fit OD: Yb')
        self.tab_matrix = MatrixTab()
        self.tabs.addTab(self.tab_matrix, 'Crescimento da matriz')
        # Importação direta disponível mesmo que nenhuma RUN esteja aberta.
        self.btn_import_fit_toolbar = QtWidgets.QPushButton('Importar conjunto no Fit...')
        self.btn_import_fit_toolbar.clicked.connect(self.tab_fit_yb.import_dataset)
        self.file_toolbar.addSeparator()
        self.file_toolbar.addWidget(self.btn_import_fit_toolbar)
        self.tabs.currentChanged.connect(self._fit_tab_activated)

        self.region_long.sigRegionChanged.connect(
            lambda: self._region_changed(self.region_long))
        self.region_trans.sigRegionChanged.connect(
            lambda: self._region_changed(self.region_trans))
        self.chk_long.toggled.connect(self.update_visibility)
        self.chk_trans.toggled.connect(self.update_visibility)
        self.btn_fit.clicked.connect(self.on_fit)
        self.btn_baseline.clicked.connect(self.open_baseline)
        self.spin_fsr.valueChanged.connect(self.clear_fit)
        self.spin_n.valueChanged.connect(self.clear_fit)
        self.update_zoom()
        self.update_visibility()
        self.resize(1360, 840)
        self._set_run_tabs_available(self.has_run)
        if not self.has_run:
            self.tabs.setCurrentWidget(self.tab_simulacao)
            self.statusBar().showMessage(
                'Simulacao pronta. Para usar dados experimentais, clique em Abrir RUN.')

    # Atualiza os conjuntos quando a página de fit é ativada.
    def _fit_tab_activated(self, index):
        if self.tabs.widget(index) is self.tab_fit_yb:
            self.tab_fit_yb.on_show()

    def _configure_time_inputs(self, intervalo):
        """Atualiza limites e valores em ms para a RUN efetivamente aberta."""
        minimo = float(self.t[0]) * 1e3
        maximo = float(self.t[-1]) * 1e3
        for spin, value in ((self.spin_time_start, intervalo[0]),
                            (self.spin_time_end, intervalo[1])):
            spin.blockSignals(True)
            try:
                spin.setRange(minimo, maximo)
                spin.setValue(float(value) * 1e3)
            finally:
                spin.blockSignals(False)

    def _update_time_inputs(self):
        """Acompanha o movimento manual da regiao azul sem alterar sua posicao."""
        a, b = self.region_long.getRegion()
        for spin, value in ((self.spin_time_start, a), (self.spin_time_end, b)):
            spin.blockSignals(True)
            try:
                spin.setValue(float(value) * 1e3)
            finally:
                spin.blockSignals(False)

    def _set_time_interval(self, inicio_s, fim_s):
        """Sincroniza as duas regioes e atualiza o zoom a partir de uma selecao."""
        self._syncing_regions = True
        try:
            self.region_long.setRegion((inicio_s, fim_s))
            self.region_trans.setRegion((inicio_s, fim_s))
        finally:
            self._syncing_regions = False
        self.update_zoom()

    def apply_time_interval(self):
        """Aplica os valores digitados em ms sem herdar a janela da RUN anterior."""
        inicio_s = self.spin_time_start.value() * 1e-3
        fim_s = self.spin_time_end.value() * 1e-3
        minimo = max(20.0 / self.rate, 0.0)
        if fim_s - inicio_s < minimo:
            QtWidgets.QMessageBox.warning(
                self, 'Intervalo de tempo invalido',
                'O fim deve ser posterior ao inicio, com pelo menos 20 amostras.\n'
                'Ajuste os dois valores em milissegundos e tente novamente.')
            self._update_time_inputs()
            return
        self._set_time_interval(inicio_s, fim_s)

    def select_entire_run(self):
        """Recupera rapidamente a selecao de toda a aquisicao ativa."""
        self._set_time_interval(float(self.t[0]), float(self.t[-1]))

    def _update_run_display(self):
        """Mostra arquivo real ou modo independente de simulacao."""
        if self.path is None:
            self.lbl_run.setText('Nenhuma RUN aberta | ' + heat_label(self.heat))
            self.lbl_run.setToolTip('Clique em Abrir RUN para analisar dados reais.')
            self.setWindowTitle('Yb Studio | Simulacao independente')
            return
        self.lbl_run.setText(
            f'{self.path.name}   |   {len(self.t)} amostras   |   '
            f'{self.rate:g} Hz   |   {heat_label(self.heat)}')
        self.lbl_run.setToolTip(str(self.path.resolve()))
        self.setWindowTitle(f'Yb Studio | {self.path.name}')

    def _set_run_tabs_available(self, loaded):
        """Apenas a simulacao fica ativa quando nao ha dados."""
        for i in range(self.tabs.count()):
            tab = self.tabs.widget(i)
            has_external = bool(getattr(getattr(self, 'tab_fit_yb', None), 'imported_sets', {}))
            self.tabs.setTabEnabled(i, loaded or tab is self.tab_simulacao or tab is self.tab_matrix or
                                    (tab is getattr(self, 'tab_fit_yb', None) and has_external))

    def open_run_dialog(self):
        """Escolhe RUN pelo sistema de arquivos; arquivo antigo fica se falhar."""
        selecionado, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, 'Abrir arquivo de aquisicao RUN', str(self.path.parent if self.path else Path.cwd()),
            'Arquivos de aquisicao (*.txt *.dat *.tsv);;Todos os arquivos (*)')
        if not selecionado:
            return
        caminho = Path(selecionado)

        # Validacao acontece ANTES de apagar a analise corrente.
        try:
            novo_t, novos_dados, nova_taxa = load_run(caminho)
            if len(novo_t) < 20:
                raise ValueError('Arquivo com menos de 20 amostras.')
        except (OSError, UnicodeError, ValueError, IndexError) as ex:
            QtWidgets.QMessageBox.warning(
                self, 'Erro ao abrir RUN',
                f'Nao foi possivel ler {caminho.name}:\n{ex}\n\n'
                'A RUN anterior foi mantida sem alteracoes.')
            return

        alteracoes = bool(self.result is not None or self.baseline_t is not None
                          or self.groups or self.tab_fit_yb.imported_sets)
        if alteracoes:
            confirmado = confirmar_sim_nao(
                self, 'Trocar arquivo RUN',
                f'Abrir {caminho.name}?\n\n'
                'Isso descarta os ajustes de FP, baselines, densidades opticas '
                'e conjuntos salvos da RUN anterior nesta sessao. '
                'Exporte os resultados que deseja guardar antes de continuar.')
            if not confirmado:
                return

        self._load_new_run(caminho, novo_t, novos_dados, nova_taxa)

    def _load_new_run(self, caminho, t, dados, taxa):
        """Substitui a aquisicao e reinicializa TODAS as analises dependentes dela."""
        self.setUpdatesEnabled(False)
        try:
            self.path = Path(caminho)
            self.heat = heat_metadata(self.path)
            self.has_run = True
            self.t, self.data, self.rate = t, dados, taxa
            self.result = None
            self.fit_bounds = None
            self.freq_full = np.full(len(t), np.nan)
            self._reset_fp_summary()
            self.clear_manual_fp_peaks()
            self.clear_fit_visuals()

            # Atualiza os panoramas completos e a regiao de zoom dos dois canais.
            self.c_long_full.setData(t, dados[:, COL_LONG])
            self.c_trans_full.setData(t, dados[:, COL_TRANS])
            fim = float(t[-1])
            # Cada nova RUN comeca com a janela de analise aberta em toda a
            # aquisicao, em vez de reutilizar os limites da RUN anterior.
            selected = (float(t[0]), fim)
            self._syncing_regions = True
            try:
                for region in (self.region_long, self.region_trans):
                    region.setBounds((float(t[0]), fim))
                    region.setRegion(selected)
            finally:
                self._syncing_regions = False
            self._configure_time_inputs(selected)
            self.update_zoom()
            self.p_full_long.setXRange(float(t[0]), fim, padding=0.02)
            for plot in (self.p_full_long, self.p_full_trans):
                plot.enableAutoRange(axis='y')
            self.p_long.setXRange(*selected, padding=0.025)
            for plot in (self.p_long, self.p_trans, self.p_fp, self.p_mod):
                plot.enableAutoRange(axis='y')

            # Esvazia dados e pontos das duas baselines, para evitar
            # referencias indevidas a um arquivo anterior.
            self.baseline_idx = None
            self.baseline_t = None
            self.baseline_signals = {}
            self.baseline_raw_signals = {}
            self.apd_correction_result = None
            self.baseline_values = {}
            self.baseline_anchors = {'long': [], 'trans': []}
            self._manual_history = {'long': [], 'trans': []}
            self._manual_seeded = {'long': False, 'trans': False}
            for ch in ('long', 'trans'):
                method = self.base_controls[ch]['method']
                method.blockSignals(True)
                try:
                    method.setCurrentIndex(0)
                finally:
                    method.blockSignals(False)
            self._baseline_controls_visibility()
            self.norm_initialized = False
            self.norm_applied.clear()
            self.norm_errors.clear()
            for ch, controls in self.norm_controls.items():
                controls['frequency'].setValue(1500)
                controls['status'].setText('Nova RUN: aguardando região.')
                self.norm_raw_curves[ch].setData([], [])
                self.norm_ref_curves[ch].setData([], [])
                self.norm_ref_regions[ch].hide()
            self.lbl_apd_mod.setText('Cada APD utiliza seu próprio último período da RUN.')
            for ch in ('long', 'trans'):
                self.base_raw[ch].setData([], [])
                self.base_original[ch].setData([], [])
                self.base_curve[ch].setData([], [])
                self.base_markers[ch].setData([], [])
            self.lbl_baseline.setText(
                'Nova RUN carregada. Selecione uma regiao na aba Dados '
                'e transfira-a para construir as baselines.')

            # Limpa a OD, seus seletores e qualquer regiao armazenada.
            self.od_values = {'long': None, 'trans': None}
            for curve in self.od_curves.values():
                curve.setData([], [])
            self._od_regions_initialized = False
            self._syncing_od_regions = True
            try:
                for region in (self.od_region_long, self.od_region_trans):
                    region.setBounds((float(t[0]), fim))
                    region.setRegion((float(t[0]), float(t[min(len(t)-1, 100)])))
            finally:
                self._syncing_od_regions = False
            self.lbl_od.setText('Nova RUN. Ajuste as baselines e gere -ln(I/I0).')

            # Conjuntos e graficos de detuning pertencem a RUN anterior.
            self._clear_detuning_curves()
            self.groups = []
            self.next_group_id = 1
            self.tab_fit_yb.reset_run()
            self.groups_list.blockSignals(True)
            try:
                self.groups_list.clear()
            finally:
                self.groups_list.blockSignals(False)
            self.group_name.setText('Conjunto 1')
            self.det_reference.blockSignals(True)
            try:
                self.det_reference.setValue(0.0)
            finally:
                self.det_reference.blockSignals(False)
            self.lbl_group_feedback.setText(
                'Nova RUN: gere a OD e salve os conjuntos desejados.')
            self.lbl_det.setText(
                'Nova RUN carregada. Ajuste o FP, calcule a OD '
                'e selecione os conjuntos para a conversao em MHz.')
            self.lbl.setText(
                'Nova RUN carregada com TODO o tempo selecionado. Arraste a '
                'faixa azul ou digite Inicio/Fim (ms) e clique em Aplicar '
                'intervalo. Depois ajuste a Airy e transfira para baseline.')
            self._update_run_display()
            self._set_run_tabs_available(True)
            self.tabs.setCurrentWidget(self.tab_signals)
            self.statusBar().showMessage(
                f'RUN carregada: {self.path.name} ({len(t)} amostras; {taxa:g} Hz)',
                10000)
        finally:
            self.setUpdatesEnabled(True)

    # --------------------------------------------------------------------
    # ETAPA 2 · BASELINE E CORREÇÃO DE APD
    # --------------------------------------------------------------------
    def _create_baseline_tab(self):
        """Aba exclusiva para a regiao selecionada, sem espectros em MHz."""
        self.tab_baseline = QtWidgets.QWidget()
        self.tabs.addTab(self.tab_baseline, 'Baseline das APDs')
        layout = QtWidgets.QVBoxLayout(self.tab_baseline)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(0)

        # Mesmo padrão da aba Fit: lateral rolável e divisória ajustável.
        self.baseline_splitter = QtWidgets.QSplitter(
            _qt_enum('Orientation', 'Horizontal'))
        self.baseline_splitter.setChildrenCollapsible(False)
        self.baseline_splitter.setHandleWidth(7)
        layout.addWidget(self.baseline_splitter, stretch=1)

        side_panel = QtWidgets.QWidget()
        side_panel.setMinimumWidth(320)
        side_layout = QtWidgets.QVBoxLayout(side_panel)
        side_layout.setContentsMargins(4, 4, 4, 4)
        side_layout.setSpacing(6)
        self.baseline_splitter.addWidget(side_panel)

        self.btn_back = QtWidgets.QPushButton('<< Voltar aos dados')
        self.btn_back.clicked.connect(lambda: self.tabs.setCurrentWidget(self.tab_signals))
        side_layout.addWidget(self.btn_back)
        self.lbl_apd_mod = QtWidgets.QLabel('Cada APD utiliza seu próprio último período da RUN.')
        self.lbl_apd_mod.setWordWrap(True)
        side_layout.addWidget(self.lbl_apd_mod)
        self.norm_controls = {}
        self.norm_applied = {}
        self.norm_errors = {}
        self.norm_initialized = False

        # As subabas à direita selecionam também os controles à esquerda.
        self.baseline_pages = QtWidgets.QTabWidget()
        self.baseline_pages.setMinimumWidth(260)
        self.baseline_control_stack = QtWidgets.QStackedWidget()
        side_layout.addWidget(self.baseline_control_stack, stretch=1)
        self.base_layouts = {}
        self.base_controls = {}
        self.btn_undo_long = QtWidgets.QPushButton('Desfazer ponto')
        self.btn_undo_trans = QtWidgets.QPushButton('Desfazer ponto')
        self.btn_clear_long = QtWidgets.QPushButton('Limpar pontos')
        self.btn_clear_trans = QtWidgets.QPushButton('Limpar pontos')
        for ch, title in (('long', 'Longitudinal'), ('trans', 'Transversal')):
            page = QtWidgets.QWidget()
            page_layout = QtWidgets.QVBoxLayout(page)
            page_layout.setContentsMargins(0, 4, 0, 0)
            self.baseline_pages.addTab(page, title)
            self.base_layouts[ch] = page_layout

            side_scroll = QtWidgets.QScrollArea()
            side_scroll.setWidgetResizable(True)
            side_widget = QtWidgets.QWidget()
            channel_layout = QtWidgets.QVBoxLayout(side_widget)
            channel_layout.setContentsMargins(4, 4, 4, 4)
            channel_layout.setSpacing(8)
            side_scroll.setWidget(side_widget)
            self.baseline_control_stack.addWidget(side_scroll)
            heading = QtWidgets.QLabel('<b>APD ' + title.lower() + '</b>')
            channel_layout.addWidget(heading)
            norm_panel = QtWidgets.QGroupBox('Normalização pelo último período')
            norm = QtWidgets.QVBoxLayout(norm_panel)
            norm.setSpacing(6)
            enabled = QtWidgets.QCheckBox('Dividir pelo último período')
            enabled.setChecked(True)
            frequency = QtWidgets.QDoubleSpinBox()
            frequency.setRange(1, 100000)
            frequency.setDecimals(4)
            frequency.setValue(1500)
            frequency.setSuffix(' Hz')
            frequency.setKeyboardTracking(False)
            norm_method = QtWidgets.QComboBox()
            for key, label in NORMALIZATION_METHODS.items():
                norm_method.addItem(label, key)
            norm_method.setCurrentIndex(norm_method.findData('linear'))
            auto = QtWidgets.QPushButton('Estimar APD')
            common = QtWidgets.QPushButton('Usar freq. medida da modulação')
            apply = QtWidgets.QPushButton('Aplicar')
            norm.addWidget(enabled)
            norm.addWidget(QtWidgets.QLabel('Frequência (Hz)'))
            norm.addWidget(frequency)
            norm.addWidget(QtWidgets.QLabel('Método de normalização'))
            norm.addWidget(norm_method)
            norm.addWidget(auto)
            norm.addWidget(common)
            norm.addWidget(apply)
            status = QtWidgets.QLabel('Aguardando região.'); status.setWordWrap(True)
            norm.addWidget(status)
            channel_layout.addWidget(norm_panel)
            self.norm_controls[ch] = dict(enabled=enabled, frequency=frequency, method=norm_method, status=status)
            auto.clicked.connect(lambda _, c=ch: self._estimate_apd_norm(c, False))
            common.clicked.connect(lambda _, c=ch: self._estimate_apd_norm(c, True))
            apply.clicked.connect(lambda _, c=ch: self._recalculate_apd_modulation(c))
            for signal in (enabled.toggled, frequency.valueChanged, norm_method.currentIndexChanged):
                signal.connect(lambda _, c=ch: self._norm_pending(c))
            panel = QtWidgets.QGroupBox('Baseline ' + title)
            form = QtWidgets.QGridLayout(panel)
            method = QtWidgets.QComboBox()
            method.addItems(['Automática · envoltória superior',
                             'Manual · pontos no gráfico'])
            window = QtWidgets.QDoubleSpinBox()
            window.setRange(.005, 20)
            window.setDecimals(3)
            window.setSingleStep(.025)
            window.setValue(.22)
            percentile = QtWidgets.QSpinBox()
            percentile.setRange(50, 99)
            percentile.setValue(90)
            smooth = QtWidgets.QDoubleSpinBox()
            smooth.setRange(0, 10)
            smooth.setDecimals(3)
            smooth.setSingleStep(.01)
            smooth.setValue(.035)
            form.setColumnStretch(1, 1)
            form.setHorizontalSpacing(6)
            form.setVerticalSpacing(6)
            form.addWidget(QtWidgets.QLabel('Método'), 0, 0, 1, 2)
            form.addWidget(method, 1, 0, 1, 2)
            for j, (label, control) in enumerate((
                ('Janela (ms)', window), ('Percentil', percentile),
                ('Suavização (ms)', smooth)), start=2):
                form.addWidget(QtWidgets.QLabel(label), j, 0)
                form.addWidget(control, j, 1)
            self.base_controls[ch] = dict(method=method, window=window,
                                          percentile=percentile, smooth=smooth)
            manual_row = QtWidgets.QHBoxLayout()
            undo = self.btn_undo_long if ch == 'long' else self.btn_undo_trans
            clear = self.btn_clear_long if ch == 'long' else self.btn_clear_trans
            undo.setToolTip('Desfazer o último ponto da baseline ' + title.lower())
            clear.setToolTip('Limpar os pontos manuais da baseline ' + title.lower())
            manual_row.addWidget(undo, 1)
            manual_row.addWidget(clear, 1)
            form.addLayout(manual_row, 5, 0, 1, 2)
            channel_layout.addWidget(panel)
            channel_layout.addStretch(1)

        self.baseline_pages.currentChanged.connect(
            self.baseline_control_stack.setCurrentIndex)
        self.baseline_control_stack.setCurrentIndex(self.baseline_pages.currentIndex())

        # Resumo e avanço permanecem visíveis independentemente da rolagem.
        self.lbl_baseline = QtWidgets.QLabel(
            'Na aba Dados, selecione um intervalo e clique em Analisar baseline da regiao.')
        self.lbl_baseline.setWordWrap(True)
        side_layout.addWidget(self.lbl_baseline)
        self.btn_od = QtWidgets.QPushButton('Gerar -ln(I / I0) >>')
        self.btn_od.clicked.connect(self.open_od)
        side_layout.addWidget(self.btn_od)

        self.baseline_splitter.addWidget(self.baseline_pages)
        self.baseline_splitter.setStretchFactor(0, 0)
        self.baseline_splitter.setStretchFactor(1, 1)
        self.baseline_splitter.setSizes([390, 970])
        self.base_windows = {}
        self.norm_raw_curves = {}
        self.norm_ref_curves = {}
        self.norm_ref_regions = {}
        self.norm_plots = {}
        for ch, col, color in (('long', COL_LONG, COLOR_LONG), ('trans', COL_TRANS, COLOR_TRANS)):
            win = pg.GraphicsLayoutWidget()
            self.base_windows[ch] = win
            self.base_layouts[ch].addWidget(win, stretch=1)
            raw_plot = win.addPlot(row=0, col=0, title='RUN inteira: APD bruto e referência repetida')
            raw_plot.setLabel('left', 'APD', units='V')
            raw_plot.setLabel('bottom', 'Tempo', units='s')
            raw_plot.addLegend(); raw_plot.showGrid(x=True, y=True, alpha=.12)
            self.norm_raw_curves[ch] = raw_plot.plot(name='APD bruto', pen=pg.mkPen(color), **self.kw)
            self.norm_ref_curves[ch] = raw_plot.plot(name='Referência experimental', pen=pg.mkPen(COLOR_BASE), **self.kw)
            region = pg.LinearRegionItem((0,0), movable=False, brush=pg.mkBrush(100,240,145,35))
            raw_plot.addItem(region); region.hide(); self.norm_ref_regions[ch] = region
            plot = win.addPlot(row=1, col=0, title='Região selecionada: construção da baseline')
            self.norm_plots[ch] = plot
            win.ci.layout.setRowStretchFactor(0, 1)
            win.ci.layout.setRowStretchFactor(1, 3)
        self.p_base_long = self.norm_plots['long']
        self.p_base_trans = self.norm_plots['trans']
        self.p_base_long.setLabel('left', 'APD longitudinal', units='V')
        self.p_base_trans.setLabel('left', 'APD transversal', units='V')
        self.p_base_long.setLabel('bottom', 'Tempo', units='s')
        self.p_base_trans.setLabel('bottom', 'Tempo', units='s')
        for plot in (self.p_base_long, self.p_base_trans):
            plot.showGrid(x=True, y=True, alpha=0.12)
            plot.addLegend(offset=(-10, 10))

        self.base_raw = {
            'long': self.p_base_long.plot(name='Medida (longitudinal)',
                pen=pg.mkPen(COLOR_LONG), **self.kw),
            'trans': self.p_base_trans.plot(name='Medida (transversal)',
                pen=pg.mkPen(COLOR_TRANS), **self.kw),
        }
        self.base_original = {
            'long': self.p_base_long.plot(name='Original (referência)',
                pen=pg.mkPen((255, 214, 62, 95), width=1, style=QtCore.Qt.PenStyle.DashLine if hasattr(QtCore.Qt, 'PenStyle') else QtCore.Qt.DashLine), **self.kw),
            'trans': self.p_base_trans.plot(name='Original (referência)',
                pen=pg.mkPen((255, 97, 187, 95), width=1, style=QtCore.Qt.PenStyle.DashLine if hasattr(QtCore.Qt, 'PenStyle') else QtCore.Qt.DashLine), **self.kw),
        }
        self.base_curve = {
            'long': self.p_base_long.plot(name='Baseline longitudinal',
                pen=pg.mkPen(COLOR_BASE, width=2)),
            'trans': self.p_base_trans.plot(name='Baseline transversal',
                pen=pg.mkPen(COLOR_BASE, width=2)),
        }
        self.base_markers = {}
        for channel, plot in (('long', self.p_base_long),
                              ('trans', self.p_base_trans)):
            scatter = pg.ScatterPlotItem(size=10,
                pen=pg.mkPen((12, 12, 12), width=1),
                brush=pg.mkBrush((255, 115, 60)))
            plot.addItem(scatter)
            self.base_markers[channel] = scatter
        self.baseline_idx = None
        self.baseline_t = None
        self.baseline_signals = {}
        self.baseline_raw_signals = {}
        self.apd_correction_result = None
        self.baseline_values = {}
        self.baseline_anchors = {'long': [], 'trans': []}
        self._manual_history = {'long': [], 'trans': []}
        self._manual_seeded = {'long': False, 'trans': False}

        for controls in self.base_controls.values():
            for control in controls.values():
                signal = (control.currentIndexChanged if isinstance(control, QtWidgets.QComboBox)
                          else control.valueChanged)
                signal.connect(self.update_baselines)
        self.btn_undo_long.clicked.connect(lambda: self.undo_point('long'))
        self.btn_undo_trans.clicked.connect(lambda: self.undo_point('trans'))
        self.btn_clear_long.clicked.connect(lambda: self.clear_manual_points('long'))
        self.btn_clear_trans.clicked.connect(lambda: self.clear_manual_points('trans'))
        # Um clique esquerdo na area do grafico insere/substitui ponto de
        # baseline no modo manual. O modo automatico ignora os cliques.
        for ch, win in self.base_windows.items():
            win.scene().sigMouseClicked.connect(lambda ev, c=ch: self._baseline_mouse_clicked(ev, c))
        self._baseline_controls_visibility()

    # --------------------------------------------------------------------
    # ETAPA 3 · DENSIDADE ÓPTICA
    # --------------------------------------------------------------------
    def _create_od_tab(self):
        """Visualiza OD em dois paineis, a partir das baselines ja escolhidas."""
        self.tab_od = QtWidgets.QWidget()
        self.tabs.addTab(self.tab_od, 'Densidade optica (-ln)')
        layout = QtWidgets.QVBoxLayout(self.tab_od)

        controls = QtWidgets.QHBoxLayout()
        layout.addLayout(controls)
        back = QtWidgets.QPushButton('<< Voltar a baseline')
        back.clicked.connect(lambda: self.tabs.setCurrentWidget(self.tab_baseline))
        controls.addWidget(back)
        self.btn_od_recalc = QtWidgets.QPushButton('Recalcular com a baseline atual')
        self.btn_od_recalc.clicked.connect(self.open_od)
        controls.addWidget(self.btn_od_recalc)
        controls.addStretch(1)
        self.btn_od_fit = QtWidgets.QPushButton('Ir para o Fit OD  →')
        self.btn_od_fit.setToolTip(
            'Abre a aba Fit OD. Para ajustar os dados, salve um conjunto '
            'na aba de detuning antes de executar o fit.')
        self.btn_od_fit.clicked.connect(
            lambda: self.tabs.setCurrentWidget(self.tab_fit_yb))
        controls.addWidget(self.btn_od_fit)

        self.lbl_od = QtWidgets.QLabel(
            'Primeiro selecione a regiao e ajuste a baseline. Depois clique em '
            'Gerar -ln(I / I0) na aba Baseline das APDs.')
        self.lbl_od.setWordWrap(True)
        layout.addWidget(self.lbl_od)

        info = QtWidgets.QLabel(
            'OD(t) = -ln[I(t) / I0(t)], calculada separadamente para cada APD. '
            'Eixo horizontal em tempo (s). Pontos com I <= 0 ou I0 <= 0 '
            'nao entram no grafico. OD negativa nao e cortada. '
            'Para obter OD fisica, corrija eventuais offsets de fundo/dark.')
        info.setWordWrap(True)
        layout.addWidget(info)

        self.od_win = pg.GraphicsLayoutWidget()
        layout.addWidget(self.od_win, stretch=1)
        self.p_od_long = self.od_win.addPlot(
            row=0, col=0, title='Densidade optica - APD longitudinal')
        self.p_od_trans = self.od_win.addPlot(
            row=1, col=0, title='Densidade optica - APD transversal')
        self.p_od_long.setLabel('left', 'OD longitudinal')
        self.p_od_trans.setLabel('left', 'OD transversal')
        self.p_od_trans.setLabel('bottom', 'Tempo', units='s')
        self.p_od_trans.setXLink(self.p_od_long)
        for plot in (self.p_od_long, self.p_od_trans):
            plot.showGrid(x=True, y=True, alpha=0.12)
        self.od_curves = {
            'long': self.p_od_long.plot(
                pen=pg.mkPen(COLOR_LONG, width=1.5), connect='finite', **self.kw),
            'trans': self.p_od_trans.plot(
                pen=pg.mkPen(COLOR_TRANS, width=1.5), connect='finite', **self.kw),
        }
        self.od_values = {'long': None, 'trans': None}
        self._od_regions_initialized = False
        self.od_region_long = pg.LinearRegionItem(
            [float(self.t[0]), float(self.t[min(len(self.t)-1, 100)])],
            brush=pg.mkBrush(104, 132, 255, 35))
        self.od_region_trans = pg.LinearRegionItem(
            self.od_region_long.getRegion(),
            brush=pg.mkBrush(104, 132, 255, 35))
        self.p_od_long.addItem(self.od_region_long)
        self.p_od_trans.addItem(self.od_region_trans)
        self.od_region_long.sigRegionChanged.connect(
            lambda: self._od_region_changed(self.od_region_long))
        self.od_region_trans.sigRegionChanged.connect(
            lambda: self._od_region_changed(self.od_region_trans))
        self._create_od_selection_controls(layout)

    def _invalidate_od(self, reason):
        """Nao deixa na tela uma OD calculada com baseline antiga."""
        if not hasattr(self, 'od_curves'):
            return
        for ch in ('long', 'trans'):
            self.od_curves[ch].setData([], [])
            self.od_values[ch] = None
        self.lbl_od.setText(reason)
        if hasattr(self, 'p_det_long'):
            self.render_detuning()

    def open_od(self):
        """Calcula -ln(I/I0) do intervalo fixado na aba de baseline."""
        if self.baseline_t is None:
            self.lbl_baseline.setText(
                'Selecione uma regiao na primeira aba antes de calcular a OD.')
            return

        if any(c['status'].text().startswith('Parâmetros alterados:') for c in self.norm_controls.values()):
            self.lbl_baseline.setText('Aplique as alterações de normalização antes de gerar a OD.')
            return
        comentarios = []
        n_sucesso = 0
        for ch, nome in (('long', 'Longitudinal'), ('trans', 'Transversal')):
            b = self.baseline_values.get(ch)
            if b is None:
                self.od_curves[ch].setData([], [])
                self.od_values[ch] = None
                comentarios.append(f'{nome}: baseline ausente (defina >= 2 pontos manuais).')
                continue
            try:
                od, invalidos = densidade_optica(self.baseline_signals[ch], b)
            except ValueError as ex:
                self.od_curves[ch].setData([], [])
                self.od_values[ch] = None
                comentarios.append(f'{nome}: {ex}')
                continue
            self.od_values[ch] = od
            # Os NaNs criam lacunas visiveis; nao ligamos regioes invalidas.
            self.od_curves[ch].setData(self.baseline_t, od, connect='finite')
            validos = len(od) - invalidos
            if validos:
                n_sucesso += 1
            comentarios.append(
                f'{nome}: {validos}/{len(od)} pontos validos'
                + (f' ({invalidos} invalidos)' if invalidos else ''))

        a, b = self.baseline_t[0]*1e3, self.baseline_t[-1]*1e3
        self.lbl_od.setText(
            f'Intervalo: {a:.4f} a {b:.4f} ms. ' + ' | '.join(comentarios)
            + '. OD = -ln(I/I0).')
        if n_sucesso:
            limits = (float(self.baseline_t[0]), float(self.baseline_t[-1]))
            self.od_region_long.setBounds(limits)
            self.od_region_trans.setBounds(limits)
            self.p_od_long.setXRange(float(self.baseline_t[0]),
                                      float(self.baseline_t[-1]), padding=0.025)
            if not self._od_regions_initialized:
                start = float(self.baseline_t[0])
                delta = float(self.baseline_t[-1] - self.baseline_t[0])
                self._set_od_region((start + 0.05*delta, start + 0.22*delta))
                self._od_regions_initialized = True
        self.render_detuning()
        self.tabs.setCurrentWidget(self.tab_od)

    # Alterna a visibilidade dos controles de baseline de acordo com o modo selecionado.
    # --------------------------------------------------------------------
    # CONTROLES DE BASELINE E NORMALIZAÇÃO
    # --------------------------------------------------------------------
    def _baseline_controls_visibility(self):
        for ch, controls in self.base_controls.items():
            manual = controls['method'].currentIndex() == 1
            for name in ('window', 'percentile', 'smooth'):
                controls[name].setEnabled(not manual)
            undo = self.btn_undo_long if ch == 'long' else self.btn_undo_trans
            clear = self.btn_clear_long if ch == 'long' else self.btn_clear_trans
            undo.setEnabled(manual)
            clear.setEnabled(manual)

    def open_baseline(self):
        """Copia os dados da caixa; nenhum dado fora dela e usado na aba."""
        i0, i1 = self.region_idx()
        if i1 - i0 < 20:
            self.lbl.setText('A regiao deve conter pelo menos 20 pontos.')
            return
        if self.baseline_idx is not None and self.baseline_idx != (i0, i1):
            if self.groups:
                confirmado = confirmar_sim_nao(
                    self, 'Nova regiao de baseline',
                    'Transferir outra regiao apaga as selecoes de conjuntos salvos '
                    'da regiao anterior. Continuar?')
                if not confirmado:
                    return
            self.groups.clear()
            self.groups_list.clear()
            self._od_regions_initialized = False
            self.lbl_group_feedback.setText('Regiao alterada; salve novos conjuntos a partir da OD.')
        self._invalidate_od('Regiao atualizada. Ajuste a baseline e gere a OD novamente.')
        self.baseline_idx = (i0, i1)
        self.baseline_t = self.t[i0:i1].copy()
        self.baseline_raw_signals = {
            'long': self.data[i0:i1, COL_LONG].copy(),
            'trans': self.data[i0:i1, COL_TRANS].copy(),
        }
        self.baseline_signals = {k: v.copy() for k, v in self.baseline_raw_signals.items()}
        if not self.norm_initialized:
            for ch, controls in self.norm_controls.items():
                try:
                    controls['frequency'].setValue(self._measured_mod_frequency())
                except (ValueError, RuntimeError):
                    controls['frequency'].setValue(1500.)
            self.norm_initialized = True
        self.norm_errors.clear()
        for ch in ('long', 'trans'):
            self._apply_apd_modulation(ch)
        self.baseline_anchors = {'long': [], 'trans': []}
        self._manual_history = {'long': [], 'trans': []}
        self._manual_seeded = {'long': False, 'trans': False}
        for ch in ('long', 'trans'):
            self.base_raw[ch].setData(self.baseline_t, self.baseline_signals[ch])
            self.base_original[ch].setData([], [])
        # A baseline automatica passa a servir de referencia quando o usuario
        # opta pelos pontos manuais; a selecao original continua intocada.
        self.update_baselines()
        for plot in self.norm_plots.values():
            plot.setXRange(float(self.baseline_t[0]), float(self.baseline_t[-1]), padding=.025)
            plot.enableAutoRange(axis='y')
        self.tabs.setCurrentWidget(self.tab_baseline)

    # Verifica se a correção de modulação precisa ser atualizada no canal.
    def _norm_pending(self, ch):
        if getattr(self, 'baseline_t', None) is not None:
            self.norm_controls[ch]['status'].setText('Parâmetros alterados: clique em Aplicar. A curva ainda usa os valores anteriores.')

    # Obtém a frequência medida da modulação usada na correção dos APDs.
    def _measured_mod_frequency(self):
        if self.result is not None:
            return float(self.result['mod'].best_values['f'])
        return estimate_mod_frequency(self.data[:, COL_MOD], self.rate)['frequency']

    # Estima os parâmetros de normalização do canal de APD.
    def _estimate_apd_norm(self, ch, common):
        if not self.has_run:
            return
        c = self.norm_controls[ch]
        try:
            col = COL_LONG if ch == 'long' else COL_TRANS
            f = self._measured_mod_frequency() if common else estimate_apd_frequency(
                self.data[:, col], self.rate, c['frequency'].value())['frequency']
            c['frequency'].setValue(f)
            self._recalculate_apd_modulation(ch)
        except (ValueError, RuntimeError) as exc:
            c['status'].setText(f'Estimativa falhou: {exc}. Resultado anterior mantido.')

    # Aplica ao canal a correção de modulação configurada.
    def _apply_apd_modulation(self, ch):
        c = self.norm_controls[ch]
        i0, i1 = self.baseline_idx
        col = COL_LONG if ch == 'long' else COL_TRANS
        raw = self.data[:, col]
        self.norm_raw_curves[ch].setData(self.t, raw)
        self.norm_errors.pop(ch, None)
        self.norm_applied.pop(ch, None)
        self.norm_ref_curves[ch].setData([], [])
        self.norm_ref_regions[ch].hide()
        plot = self.norm_plots[ch]
        if not c['enabled'].isChecked():
            self.baseline_signals[ch] = raw[i0:i1].copy()
            plot.setLabel('left', 'APD', units='V')
            c['status'].setText('Aplicado: sinal bruto, normalização desligada.')
            return
        f, method = c['frequency'].value(), c['method'].currentData()
        try:
            r = normalize_last_period(raw, self.rate, f, method=method)
        except (ValueError, RuntimeError, FloatingPointError) as exc:
            self.norm_errors[ch] = str(exc)
            self.baseline_signals[ch] = np.full(i1-i0, np.nan)
            c['status'].setText(f'Normalização inválida: {exc}. Corrija e clique Aplicar.')
            return
        self.norm_applied[ch] = r
        self.baseline_signals[ch] = r['transmission'][i0:i1].copy()
        self.norm_ref_curves[ch].setData(self.t, r['reference'])
        self.norm_ref_regions[ch].setRegion((self.t[0]+r['reference_start']/self.rate, self.t[-1]))
        self.norm_ref_regions[ch].show()
        plot.setLabel('left', 'Transmissão I/Iref')
        c['status'].setText(f"Aplicado: {f:.4f} Hz | {r['period_samples']:.6f} amostras/ciclo | "
                            f"{NORMALIZATION_METHODS[method]} | fechamento: {100*r['seam_relative']:+.2f}%")

    # Reestima a normalização do APD e atualiza as curvas.
    def _recalculate_apd_modulation(self, ch):
        if self.baseline_t is None or not self.baseline_raw_signals:
            return
        self._apply_apd_modulation(ch)
        # Pontos manuais têm coordenadas de intensidade; não reutilizar de outra normalização.
        self.baseline_anchors[ch] = []
        self._manual_history[ch] = []
        self._manual_seeded[ch] = False
        self._invalidate_od('Normalização alterada. Refaça a baseline deste APD e gere a OD.')
        self.base_raw[ch].setData(self.baseline_t, self.baseline_signals[ch], connect='finite')
        self.base_original[ch].setData([], [])
        self.norm_plots[ch].enableAutoRange(axis='y')
        self.update_baselines()

    # Atualiza as referências I₀ dos canais conforme a estratégia escolhida.
    def update_baselines(self, *args):
        self._baseline_controls_visibility()
        if self.baseline_t is None:
            return
        descriptions = []
        for ch, title in (('long', 'Longitudinal'), ('trans', 'Transversal')):
            control = self.base_controls[ch]
            if ch in self.norm_errors:
                self.baseline_values[ch] = None
                self.base_curve[ch].setData([], [])
                self.base_markers[ch].setData([], [])
                descriptions.append(f'{title}: normalização inválida')
                continue
            manual = control['method'].currentIndex() == 1
            if manual and not self._manual_seeded[ch]:
                upper = baseline_superior(
                    self.baseline_t, self.baseline_signals[ch],
                    control['window'].value(), control['percentile'].value(),
                    control['smooth'].value())
                indices = np.unique(np.linspace(0, len(self.baseline_t)-1, 5).astype(int))
                self.baseline_anchors[ch] = [
                    (float(self.baseline_t[j]), float(upper[j])) for j in indices]
                self._manual_history[ch] = []
                self._manual_seeded[ch] = True
            if manual:
                anchors = self.baseline_anchors[ch]
                baseline = baseline_pontos(self.baseline_t, anchors) if len(anchors) >= 2 else None
                if anchors:
                    a = np.asarray(sorted(anchors))
                    self.base_markers[ch].setData(a[:, 0], a[:, 1])
                else:
                    self.base_markers[ch].setData([], [])
                descriptions.append(f'{title}: manual ({len(anchors)} pontos)')
            else:
                baseline = baseline_superior(
                    self.baseline_t, self.baseline_signals[ch],
                    control['window'].value(), control['percentile'].value(),
                    control['smooth'].value())
                self.base_markers[ch].setData([], [])
                descriptions.append(f'{title}: automática')
            self.baseline_values[ch] = baseline
            if baseline is None:
                self.base_curve[ch].setData([], [])
            else:
                self.base_curve[ch].setData(self.baseline_t, baseline)
        a, b = self.baseline_t[0]*1e3, self.baseline_t[-1]*1e3
        self.lbl_baseline.setText(
            f'Região fixa: {a:.4f} a {b:.4f} ms. ' + ' | '.join(descriptions) +
            '. As duas baselines são independentes. No modo manual, clique no respectivo gráfico.')
        self._invalidate_od('Baseline alterada. Clique em Gerar -ln(I / I0) para atualizar as curvas.')

    # Registra pontos manuais escolhidos no gráfico de baseline.
    def _baseline_mouse_clicked(self, ev, channel):
        if self.baseline_t is None:
            return
        left_button = (QtCore.Qt.MouseButton.LeftButton if hasattr(QtCore.Qt, 'MouseButton')
                       else QtCore.Qt.LeftButton)
        if ev.button() != left_button:
            return
        for ch, plot in ((channel, self.norm_plots[channel]),):
            if ch in self.norm_errors:
                return
            view = plot.getViewBox()
            if not view.sceneBoundingRect().contains(ev.scenePos()):
                continue
            if self.base_controls[ch]['method'].currentIndex() != 1:
                return
            pt = view.mapSceneToView(ev.scenePos())
            x = float(np.clip(pt.x(), self.baseline_t[0], self.baseline_t[-1]))
            y = float(pt.y())
            if not np.isfinite(y):
                return
            anchors = self.baseline_anchors[ch]
            self._manual_history[ch].append(list(anchors))
            # Clique muito proximo a um ponto existente substitui-o.
            tolerance = .015 * (self.baseline_t[-1]-self.baseline_t[0])
            if anchors:
                near = int(np.argmin([abs(ax-x) for ax, ay in anchors]))
                if abs(anchors[near][0]-x) < tolerance:
                    anchors.pop(near)
            anchors.append((x,y))
            self.update_baselines()
            ev.accept()
            return

    def undo_point(self, channel):
        """Recupera o estado anterior, inclusive quando um ponto foi substituido."""
        history = self._manual_history[channel]
        if not history:
            return
        self.baseline_anchors[channel] = history.pop()
        self.update_baselines()

    def clear_manual_points(self, channel):
        """Limpa apenas a baseline manual do APD solicitado."""
        self.baseline_anchors[channel] = []
        self._manual_history[channel] = []
        self._manual_seeded[channel] = True  # não repovoar após limpar
        self.base_markers[channel].setData([], [])
        self.baseline_values[channel] = None
        self.base_curve[channel].setData([], [])
        self._invalidate_od('Pontos de ' + channel + ' limpos. Defina pelo menos dois pontos.')
        self.update_baselines()

    # Sincroniza as regiões gráficas de tempo dos dois APDs.
    # --------------------------------------------------------------------
    # SELEÇÃO TEMPORAL E CALIBRAÇÃO FABRY–PEROT
    # --------------------------------------------------------------------
    def _region_changed(self, source):
        if self._syncing_regions:
            return
        self._syncing_regions = True
        try:
            other = self.region_trans if source is self.region_long else self.region_long
            other.setRegion(source.getRegion())
        finally:
            self._syncing_regions = False
        self.update_zoom()

    # Converte o intervalo temporal selecionado em índices de amostras.
    def region_idx(self):
        left, right = self.region_long.getRegion()
        i0, i1 = np.searchsorted(self.t, (left, right))
        return max(0, int(i0)), min(len(self.t), int(i1))

    def clear_manual_fp_peaks(self):
        """Remove picos da selecao manual, sem apagar a RUN nem a OD."""
        self.manual_fp_indices = []
        if hasattr(self, 'c_fp_manual'):
            self.c_fp_manual.setData([], [])

    # Atualiza os marcadores dos picos de FP selecionados manualmente.
    def _draw_manual_fp_peaks(self):
        if not self.manual_fp_indices:
            self.c_fp_manual.setData([], [])
            return
        i0, i1 = self.region_idx()
        selected = [i for i in self.manual_fp_indices if i0 <= i < i1]
        self.c_fp_manual.setData(self.t[selected], self.data[selected, COL_FP])

    def _on_fp_manual_click(self, event):
        """Escolhe/remova picos do FP por cliques aproximados nos maximos."""
        if not self.chk_manual_fp.isChecked():
            return
        left_button = (QtCore.Qt.MouseButton.LeftButton
                       if hasattr(QtCore.Qt, 'MouseButton') else QtCore.Qt.LeftButton)
        if event.button() != left_button:
            return
        if not self.p_fp.vb.sceneBoundingRect().contains(event.scenePos()):
            return
        time_click = float(self.p_fp.vb.mapSceneToView(event.scenePos()).x())
        lo, hi = self.region_idx()
        near = int(np.searchsorted(self.t, time_click))
        if near < lo or near >= hi:
            return
        # Clique a aproximadamente 8 us do maximo; evita exigir posicionamento
        # subamostral em graficos com varios milhares de pontos.
        radius = max(6, int(round(8e-6*self.rate)))
        a, b = max(lo, near-radius), min(hi, near+radius+1)
        if b <= a:
            return
        from scipy.ndimage import gaussian_filter1d
        smoothed = gaussian_filter1d(self.data[a:b, COL_FP], sigma=1.5)
        idx = a + int(np.argmax(smoothed))
        toggle_threshold = max(4, int(round(3e-6*self.rate)))
        exists = next((old for old in self.manual_fp_indices
                       if abs(old-idx) <= toggle_threshold), None)
        if exists is not None:
            self.manual_fp_indices.remove(exists)
        else:
            self.manual_fp_indices.append(idx)
            self.manual_fp_indices.sort()
        self._draw_manual_fp_peaks()
        self.lbl.setText(
            f'{len(self.manual_fp_indices)} picos manuais marcados (X magenta). '
            'Clique novamente para remover. Marque pelo menos quatro picos da '
            'mesma familia em uma ou mais rampas, depois Ajustar Airy global.')

    # Limpa as curvas e os marcadores da calibração anterior.
    def clear_fit_visuals(self):
        for curve in (self.c_fp_fit, self.c_main, self.c_mod_fit):
            curve.setData([], [])

    def clear_fit(self, *args):
        """Invalida a calibracao ao alterar parametros fisicos do ajuste FP."""
        self.result = None
        self.fit_bounds = None
        self.freq_full[:] = np.nan
        if hasattr(self, 'det_reference'):
            self.det_reference.blockSignals(True)
            self.det_reference.setValue(0.0)
            self.det_reference.blockSignals(False)
        self.clear_fit_visuals()
        self._reset_fp_summary()
        if hasattr(self, 'p_det_long'):
            self.render_detuning()

    # Atualiza os gráficos com os dados do intervalo temporal selecionado.
    def update_zoom(self):
        # Atualizar apenas as curvas nao basta: setXRange() na troca de RUN
        # desativa o auto-range de X. Sem esta linha, os paines inferiores
        # ficam presos ao intervalo da RUN anterior ao mover a faixa azul.
        left, right = self.region_long.getRegion()
        self._update_time_inputs()
        i0, i1 = self.region_idx()
        if i1 <= i0:
            return
        t = self.t[i0:i1]
        self.c_long.setData(t, self.data[i0:i1, COL_LONG])
        self.c_trans.setData(t, self.data[i0:i1, COL_TRANS])
        self.c_fp.setData(t, self.data[i0:i1, COL_FP])
        self.c_mod.setData(t, self.data[i0:i1, COL_MOD])
        self._draw_manual_fp_peaks()
        # Os paineis longitudinal, transversal, FP e modulacao compartilham X.
        # Basta atualizar o primeiro para que todos acompanhem a selecao.
        if right > left:
            self.p_long.setXRange(float(left), float(right), padding=0.02)
        # Apenas as curvas de fit no painel mudam; conserva a calibracao
        # anterior, que ainda pode servir a conjuntos dentro de sua cobertura.
        self.clear_fit_visuals()
        self._draw_whole_run_fp_fit_in_zoom()

    # Mostra ou oculta curvas de APD segundo os controles de visualização.
    def update_visibility(self, *args):
        show_long = self.chk_long.isChecked()
        show_trans = self.chk_trans.isChecked()
# Mostra/esconde o GRAFICO correspondente, sem sobrepor canais.
        for p in (self.p_full_long, self.p_long):
            p.setVisible(show_long)
        for p in (self.p_full_trans, self.p_trans):
            p.setVisible(show_trans)

    # Reinicia indicadores de qualidade e estado da calibração.
    def _reset_fp_summary(self, status='Aguardando calibração', state='idle'):
        if not hasattr(self, 'fp_metrics'):
            return
        for metric in self.fp_metrics.values():
            metric.setText('—')
        _set_result_state(self.fp_state, state, status)
        self.fp_alert.setVisible(False)
        self.fp_alert.setText('')
        self.fp_export_info.setText((self.path.name if self.path else 'Sem RUN') + ' | ' + heat_label(self.heat))
        self._fp_result_detail_text = ''
        self.btn_fp_details.setEnabled(False)

    # Apresenta métricas e alertas do ajuste Fabry–Perot.
    def _display_fp_summary(self, result):
        # Formata a métrica de calibração para exibição.
        def num(key, fmt):
            try:
                v = float(result[key])
                return format(v, fmt) if np.isfinite(v) else '—'
            except (KeyError, TypeError, ValueError):
                return '—'

        self.fp_export_info.setText((self.path.name if self.path else 'Sem RUN') + ' | ' + heat_label(self.heat) + '\n' + calibration_label(result))
        self.fp_metrics['r2'].setText(num('r2_main', '.3f'))
        rms = num('rms_mhz', '.1f')
        self.fp_metrics['rms'].setText(f'{rms} MHz' if rms != '—' else rms)
        self.fp_metrics['finesse'].setText(num('finesse', '.1f'))
        self.fp_metrics['fsrs'].setText(num('n_fsrs_ramp', '.2f'))
        self.fp_metrics['ramps'].setText(
            f"{int(result.get('avg_n_up', 0))} / {int(result.get('avg_n_down', 0))}")
        measured_hz = result.get('mod_frequency_hz', result['mod'].best_values['f'])
        self.fp_metrics['modf'].setText(f'{measured_hz:.2f} Hz')
        quality = str(result.get('quality', '')).strip()
        has_warn = ('alert' in quality.lower() or 'ambigu' in quality.lower()
                    or 'verificar' in quality.lower() or 'avis' in quality.lower()
                    or 'preliminar' in quality.lower() or 'cuidado' in quality.lower())
        _set_result_state(self.fp_state, 'warn' if has_warn else 'ok',
                          'Concluído · revisar avisos' if has_warn else 'Ajuste numérico concluído')
        display_quality = (quality[:135] + '…') if len(quality) > 135 else quality
        self.fp_alert.setText('Atenção: ' + display_quality if has_warn else '')
        self.fp_alert.setToolTip(quality + '\nAjuste numérico não garante calibração física validada.')
        self.fp_alert.setVisible(has_warn)
        self.btn_fp_details.setEnabled(True)
        r = result
        self._fp_result_detail_text = (
            'Fabry–Perot — ajuste das médias (RUN inteira)\n\n'
            f"Procedimento: {r.get('selection_mode', '—')}\n"
            f"Modulação MEDIDA na RUN: {r['mod'].best_values['f']:.3f} Hz\n"
            f"R² da senoide medida: {r['mod'].r2:.5f}\n"
            'A frequência do cabeçalho NÃO é utilizada no ajuste.\n' 
            f"FSR de referência: {num('fsr_mhz', '.2f')} MHz\n"
            f"FSR por rampa: {num('n_fsrs_ramp', '.3f')}\n"
            f"R² principal: {num('r2_main', '.4f')}\n"
            f"R² subida: {num('avg_up_r2', '.4f')}\n"
            f"R² descida: {num('avg_down_r2', '.4f')}\n"
            f"RMS dos centros: {num('rms_mhz', '.2f')} MHz\n"
            f"Finesse efetiva: {num('finesse', '.2f')}\n"
            f"FSR no eixo de modulação: {num('period_v', '.5f')} V\n"
            f"Fator: {num('factor', '.2f')} MHz/V\n"
            f"Rampas médias: {r.get('avg_n_up', '?')} subida(s), "
            f"{r.get('avg_n_down', '?')} descida(s)\n\n"
            f"Qualidade / avisos: {quality or 'sem avisos automáticos'}\n\n"
            'O FSR absoluto, a atribuição das ordens e a qualidade da calibração '
            'devem ser validados experimentalmente.')

    # Mostra o relatório completo da calibração em diálogo.
    def show_fp_result_details(self):
        if not self._fp_result_detail_text:
            return
        QtWidgets.QMessageBox.information(
            self, 'Resultado completo · Fabry–Perot', self._fp_result_detail_text)

    def on_fit(self):
        """Ajusta o FP usando TODA a RUN, independente da selecao das APDs."""
        if not getattr(self, 'has_run', self.path is not None):
            self._reset_fp_summary('Abra uma RUN', 'idle')
            self.lbl.setText('Abra uma RUN antes de ajustar o Fabry-Perot.')
            return
        if len(self.t)<1000:
            self._reset_fp_summary('RUN muito curta', 'warn')
            self.lbl.setText('A RUN e curta demais para extrair medias do FP.')
            return
        self.btn_fit.setEnabled(False)
        _set_result_state(self.fp_state, 'idle', 'Calculando médias e Airy…')
        self.lbl.setText('Ajustando médias do FP (subida e descida) na RUN inteira…')
        QtWidgets.QApplication.processEvents()
        try:
            result = fit_fp_average_all(
                self.t, self.data[:, COL_FP], self.data[:, COL_MOD],
                fsr_mhz=self.spin_fsr.value())
        except Exception as error:
            self.clear_fit()
            _set_result_state(self.fp_state, 'error', 'Falha na calibração')
            self.lbl.setText(f'Calibração FP não realizada: {error}')
            return
        finally:
            self.btn_fit.setEnabled(True)

        self.det_reference.blockSignals(True)
        try:
            self.det_reference.setValue(0.0)
        finally:
            self.det_reference.blockSignals(False)
        self.result = result
        self.fit_bounds = (float(self.t[0]), float(self.t[-1]))
        # Toda a RUN tem a mesma calibracao; a regiao APD nao controla o fit.
        self.freq_full = np.asarray(result['freq'], float).copy()
        self._draw_whole_run_fp_fit_in_zoom()
        self._display_fp_summary(result)
        self.lbl.setText(
            'Calibração calculada com a RUN inteira. Arraste a região azul somente '
            'para escolher as APDs; use “Ver FP médio” para inspecionar o ajuste.')
        self.update_visibility()
        self.render_detuning()

    def _draw_whole_run_fp_fit_in_zoom(self):
        """Desenha o fit calculado na RUN completa apenas na janela visual da APD."""
        result = self.result
        if result is None or len(result.get('fp_curve', [])) != len(self.t):
            return
        i0, i1 = self.region_idx()
        if i1 <= i0:
            return
        s = slice(i0, i1)
        self.c_mod_fit.setData(self.t[s], result['mod_curve'][s])
        self.c_fp_fit.setData(self.t[s], result['fp_curve'][s])
        peak_t = np.asarray(result['peak_times'], float)
        visible = (peak_t >= self.t[i0]) & (peak_t <= self.t[i1-1])
        peak_t = peak_t[visible]
        self.c_main.setData(peak_t, np.interp(peak_t, self.t,
                            self.data[:, COL_FP]) if len(peak_t) else [])

    # Solicita um caminho para salvar a figura de dados brutos.
    # --------------------------------------------------------------------
    # RELATÓRIOS DA AQUISIÇÃO
    # --------------------------------------------------------------------
    def _raw_export_path(self, suffix, title):
        if not self.has_run:
            return None
        name, _ = QtWidgets.QFileDialog.getSaveFileName(self, title,
            str(self.path.with_name(self.path.stem + suffix + '.png')), 'PNG (*.png)')
        return Path(name).with_suffix('.png') if name else None

    # Exporta a figura experimental por meio da rotina de entrada/saída.
    def export_raw_image(self):
        path = self._raw_export_path('_calibracao', 'Exportar dados e calibração')
        if path is None:
            return
        try:
            export_raw_image(path, self.t, self.data, self.region_idx(), self.result,
                             source=self.path.name, heat=self.heat)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, 'Erro ao exportar', str(exc))
            return
        self.statusBar().showMessage(f'PNG salvo: {path}', 8000)

    # Salva a imagem da página de dados experimentais.
    def export_raw_print(self):
        path = self._raw_export_path('_print_calibracao', 'Exportar print da aba')
        if path is None:
            return
        try:
            QtWidgets.QApplication.processEvents()
            pixmap = self.tab_signals.grab()
            if pixmap.isNull() or not pixmap.save(str(path), 'PNG'):
                raise RuntimeError('Não foi possível salvar a captura da aba.')
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, 'Erro ao exportar', str(exc))
            return
        self.statusBar().showMessage(f'Print salvo: {path}', 8000)

    def show_fp_average(self):
        """Exibe a media e a Airy nos dois sentidos, sem alterar a analise."""
        if self.result is None or 'avg_x' not in self.result:
            QtWidgets.QMessageBox.information(self, 'FP medio',
                'Clique em Calibrar FP (RUN inteira) primeiro.')
            return
        r = self.result
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle('Fabry-Perot medio | subida e descida')
        dialog.resize(1080, 680)
        layout = QtWidgets.QVBoxLayout(dialog)
        note = QtWidgets.QLabel(
            f"Curvas medias independentes: {r['avg_n_up']} subidas e "
            f"{r['avg_n_down']} descidas. "
            'A media e alinhada pela tensao da modulacao, nao por intervalos iguais de tempo. '
            'A atribuicao entre sentidos pode ter ambiguidade de FSR.')
        note.setWordWrap(True)
        layout.addWidget(note)
        graphics = pg.GraphicsLayoutWidget()
        layout.addWidget(graphics, stretch=1)
        kw = dict(autoDownsample=True, downsampleMethod='peak')
        for row, title, raw_key, fit_key, color in (
            (0, 'Rampa crescente', 'avg_up', 'avg_fit_up', '#E9B85F'),
            (1, 'Rampa decrescente', 'avg_down', 'avg_fit_down', '#4FC2E7')):
            plot = graphics.addPlot(row=row, col=0, title=title)
            plot.setLabel('left', 'FP', units='V')
            plot.setLabel('bottom', 'Modulacao ajustada', units='V')
            plot.showGrid(x=True, y=True, alpha=.15)
            plot.addLegend()
            plot.plot(r['avg_x'], r[raw_key], pen=pg.mkPen(color, width=1.6),
                      name='Media das aquisicoes', **kw)
            plot.plot(r['avg_x'], r[fit_key],
                      pen=pg.mkPen('#F28C9E', width=2.2), name='Fit de Airy')
        close = QtWidgets.QPushButton('Fechar')
        close.clicked.connect(dialog.accept)
        layout.addWidget(close)
        dialog.exec() if hasattr(dialog, 'exec') else dialog.exec_()

    # --------------------------------------------------------------------
    # ETAPAS 3–4 · CONJUNTOS DE OD E FREQUÊNCIA
    # --------------------------------------------------------------------
    def _create_od_selection_controls(self, layout):
        """Seleciona grupos independentes SOBRE a OD ja calculada."""
        row = QtWidgets.QHBoxLayout()
        layout.addLayout(row)
        row.addWidget(QtWidgets.QLabel('Nome do conjunto:'))
        self.group_name = QtWidgets.QLineEdit('Conjunto 1')
        self.group_name.setMaximumWidth(180)
        row.addWidget(self.group_name)
        self.btn_add_group = QtWidgets.QPushButton('Salvar regiao marcada (dois APDs)')
        self.btn_add_group.clicked.connect(self.add_group)
        row.addWidget(self.btn_add_group)
        self.btn_to_det = QtWidgets.QPushButton('Analisar conjuntos em detuning >>')
        self.btn_to_det.clicked.connect(self.show_detuning)
        row.addWidget(self.btn_to_det)
        row.addStretch(1)
        self.lbl_group_feedback = QtWidgets.QLabel(
            'Arraste a caixa em uma das duas ODs; ela se sincroniza no outro canal. '
            'Salve quantos conjuntos quiser e depois abra a aba de detuning.')
        self.lbl_group_feedback.setWordWrap(True)
        layout.addWidget(self.lbl_group_feedback)

    # Atualiza as duas regiões selecionáveis dos gráficos de OD.
    def _set_od_region(self, values):
        self._syncing_od_regions = True
        try:
            self.od_region_long.setRegion(values)
            self.od_region_trans.setRegion(values)
        finally:
            self._syncing_od_regions = False

    # Sincroniza o intervalo da OD entre os canais.
    def _od_region_changed(self, source):
        if self._syncing_od_regions:
            return
        self._syncing_od_regions = True
        try:
            other = (self.od_region_trans if source is self.od_region_long
                     else self.od_region_long)
            other.setRegion(source.getRegion())
        finally:
            self._syncing_od_regions = False

    def _create_detuning_tab(self):
        """Analisa individualmente ou compara varias varreduras do MESMO espectro."""
        self.tab_detuning = QtWidgets.QWidget()
        self.tabs.addTab(self.tab_detuning, 'Conjuntos / detuning (MHz)')
        layout = QtWidgets.QVBoxLayout(self.tab_detuning)
        buttons = QtWidgets.QHBoxLayout()
        layout.addLayout(buttons)
        back = QtWidgets.QPushButton('<< Voltar a OD')
        back.clicked.connect(lambda: self.tabs.setCurrentWidget(self.tab_od))
        buttons.addWidget(back)
        buttons.addWidget(QtWidgets.QLabel('Visualizacao:'))
        self.det_mode = QtWidgets.QComboBox()
        self.det_mode.addItems(['Conjunto selecionado', 'Comparar conjuntos marcados',
                                'Comparar e mostrar media dos marcados'])
        self.det_mode.currentIndexChanged.connect(self.render_detuning)
        buttons.addWidget(self.det_mode)
        buttons.addStretch(1)
        buttons.addWidget(QtWidgets.QLabel('Origem relativa FP (MHz):'))
        self.det_reference = QtWidgets.QDoubleSpinBox()
        self.det_reference.setRange(-1e6, 1e6)
        self.det_reference.setDecimals(2)
        self.det_reference.setSingleStep(25.0)
        self.det_reference.setValue(0.0)
        self.det_reference.setToolTip(
            'Deslocamento COMUM, em MHz, no eixo de frequencia relativa do FP. '
            'Zero = origem instrumental do ajuste. O 174Yb nao foi identificado.')
        self.det_reference.valueChanged.connect(self.render_detuning)
        buttons.addWidget(self.det_reference)
        self.btn_clear_ref = QtWidgets.QPushButton('Voltar origem a zero')
        self.btn_clear_ref.clicked.connect(lambda: self.det_reference.setValue(0.0))
        buttons.addWidget(self.btn_clear_ref)

        text = QtWidgets.QLabel(
            'Visualizacao apenas: OD = -ln(I/I0) no eixo de frequencia calibrado '
            'pelo Fabry-Perot. Delta_rel = sinal * (nu_FP - origem_relativa). '
            'A origem e AJUSTAVEL, comum a todas as medidas, mas nao corresponde '
            'automaticamente a transicao do 174Yb. Nenhum pico e identificado '
            'ou ajustado nesta etapa.')
        text.setWordWrap(True)
        layout.addWidget(text)
        polarity_controls = QtWidgets.QHBoxLayout()
        layout.addLayout(polarity_controls)
        polarity_controls.addWidget(QtWidgets.QLabel('Sentido fisico da varredura:'))
        self.det_polarity = QtWidgets.QComboBox()
        self.det_polarity.addItems([
            'Modulacao crescente = frequencia crescente (+)',
            'Modulacao crescente = frequencia decrescente (-)',
        ])
        self.det_polarity.setToolTip(
            'O FP determina o modulo da escala. Escolha o sinal fisico '
            'conforme a resposta conhecida do laser a modulacao.')
        self.det_polarity.currentIndexChanged.connect(self.render_detuning)
        polarity_controls.addWidget(self.det_polarity)
        polarity_controls.addStretch(1)
        self.lbl_det = QtWidgets.QLabel('Calcule a OD e salve um ou mais conjuntos.')
        self.lbl_det.setWordWrap(True)
        layout.addWidget(self.lbl_det)

        content = QtWidgets.QHBoxLayout()
        layout.addLayout(content, stretch=1)
        side = QtWidgets.QVBoxLayout()
        content.addLayout(side, stretch=0)
        side.addWidget(QtWidgets.QLabel('Conjuntos salvos (marque para comparar):'))
        self.groups_list = QtWidgets.QListWidget()
        self.groups_list.setMinimumWidth(255)
        self.groups_list.setMaximumWidth(330)
        self.groups_list.setSelectionMode(
            QtWidgets.QAbstractItemView.SelectionMode.SingleSelection
            if hasattr(QtWidgets.QAbstractItemView, 'SelectionMode')
            else QtWidgets.QAbstractItemView.SingleSelection)
        self.groups_list.currentRowChanged.connect(self.render_detuning)
        self.groups_list.itemChanged.connect(self.render_detuning)
        side.addWidget(self.groups_list, stretch=1)
        self.btn_detuning_fit = QtWidgets.QPushButton('Ir para Fit OD: Yb →')
        self.btn_detuning_fit.setToolTip(
            'Abre o ajuste espectral usando o conjunto selecionado, sem '
            'precisar selecioná-lo novamente na aba Fit.')
        self.btn_detuning_fit.clicked.connect(self.go_to_fit_from_detuning)
        side.addWidget(self.btn_detuning_fit)
        self.btn_jump_group = QtWidgets.QPushButton('Mostrar intervalo na OD')
        self.btn_jump_group.clicked.connect(self.jump_to_od_group)
        side.addWidget(self.btn_jump_group)
        self.btn_remove_group = QtWidgets.QPushButton('Excluir conjunto selecionado')
        self.btn_remove_group.clicked.connect(self.remove_group)
        side.addWidget(self.btn_remove_group)
        self.btn_export_single = QtWidgets.QPushButton('Salvar conjunto selecionado (.csv)')
        self.btn_export_single.clicked.connect(self.export_selected_group)
        side.addWidget(self.btn_export_single)
        self.btn_export_groups = QtWidgets.QPushButton('Exportar marcados (CSVs em pasta)')
        self.btn_export_groups.clicked.connect(self.export_groups)
        side.addWidget(self.btn_export_groups)
        self.btn_export_zip = QtWidgets.QPushButton('Exportar TODOS (.zip)')
        self.btn_export_zip.clicked.connect(self.export_all_groups_zip)
        side.addWidget(self.btn_export_zip)
        self.groups = []
        self.next_group_id = 1

        self.det_win = pg.GraphicsLayoutWidget()
        content.addWidget(self.det_win, stretch=1)
        self.p_det_long = self.det_win.addPlot(
            row=0, col=0, title='Densidade optica - longitudinal')
        self.p_det_trans = self.det_win.addPlot(
            row=1, col=0, title='Densidade optica - transversal')
        self.p_det_trans.setXLink(self.p_det_long)
        self.p_det_long.setLabel('left', 'OD longitudinal')
        self.p_det_trans.setLabel('left', 'OD transversal')
        self.p_det_trans.setLabel('bottom', 'Detuning relativo (FP)', units='MHz')
        # Ambos os graficos compartilham MHz, sem prefixos automaticos SI.
        for p_mhz in (self.p_det_long, self.p_det_trans):
            p_mhz.getAxis('bottom').enableAutoSIPrefix(False)
        for plot in (self.p_det_long, self.p_det_trans):
            plot.showGrid(x=True, y=True, alpha=0.12)
        self.det_legend_long = self.p_det_long.addLegend(offset=(-10, 10))
        self.det_legend_trans = self.p_det_trans.addLegend(offset=(-10, 10))
        # Linha em Delta_rel=0, com origem instrumental ajustavel.
        self.det_zero_lines = []
        for plot in (self.p_det_long, self.p_det_trans):
            line = pg.InfiniteLine(pos=0, angle=90,
                                   pen=pg.mkPen((170, 170, 170), width=1),
                                   movable=False)
            plot.addItem(line, ignoreBounds=True)
            line.setVisible(True)
            self.det_zero_lines.append(line)
        self.det_curves = []

    # Salva a região de OD selecionada como conjunto para análise em frequência.
    def add_group(self):
        if self.baseline_t is None or all(self.od_values[ch] is None for ch in ('long', 'trans')):
            QtWidgets.QMessageBox.warning(
                self, 'Calcule a OD primeiro',
                'Faca as baselines e clique em Gerar -ln(I/I0) antes de salvar conjuntos.')
            return
        left, right = sorted(self.od_region_long.getRegion())
        a, b = float(self.baseline_t[0]), float(self.baseline_t[-1])
        if left < a or right > b:
            QtWidgets.QMessageBox.warning(self, 'Regiao fora da OD',
                'Selecione um conjunto totalmente contido no intervalo de OD.')
            return
        n = int(np.count_nonzero((self.baseline_t >= left) & (self.baseline_t <= right)))
        if n < 20:
            QtWidgets.QMessageBox.warning(self, 'Intervalo curto',
                'Selecione pelo menos 20 amostras para formar um conjunto.')
            return
        try:
            if self.result is None:
                raise ValueError('Calibre o FP antes de salvar o conjunto.')
            sentido = sentido_modulacao(left, right, self.result['t0'], self.result['mod'].best_values)
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, 'Sentido da modulação', str(exc))
            return
        nome = self.group_name.text().strip() or f'Conjunto {self.next_group_id}'
        group = {'id': self.next_group_id, 'nome': nome,
                 'inicio': left, 'fim': right, 'sentido_modulacao': sentido,
                 'cor': COLORS_GROUP[(self.next_group_id - 1) % len(COLORS_GROUP)]}
        self.groups.append(group)
        self.next_group_id += 1
        item = QtWidgets.QListWidgetItem(f"{nome} [{sentido}] | {left*1e3:.3f}–{right*1e3:.3f} ms")
        item.setFlags(item.flags() | ITEM_CHECKABLE)
        item.setCheckState(CHECKED)
        self.groups_list.blockSignals(True)
        try:
            self.groups_list.addItem(item)
            self.groups_list.setCurrentRow(len(self.groups)-1)
        finally:
            self.groups_list.blockSignals(False)
        self.group_name.setText(f'Conjunto {self.next_group_id}')
        self.lbl_group_feedback.setText(
            f'{nome} [{sentido}] salvo ({left*1e3:.3f}–{right*1e3:.3f} ms); '
            f'{len(self.groups)} conjunto(s) registrado(s). '
            'Mova a caixa para o proximo ou abra a analise em detuning.')
        self.render_detuning()

    # Determina quais conjuntos devem ser apresentados no gráfico.
    def _group_indices_to_display(self):
        if self.det_mode.currentIndex() == 0:
            idx = self.groups_list.currentRow()
            return [idx] if 0 <= idx < len(self.groups) else []
        return [i for i in range(len(self.groups))
                if self.groups_list.item(i).checkState() == CHECKED]

    # Localiza o conjunto atualmente selecionado na lista.
    def _current_group(self):
        i = self.groups_list.currentRow()
        return self.groups[i] if 0 <= i < len(self.groups) else None

    # Recupera os dados calibrados de um conjunto temporal.
    def _prepared_group(self, group):
        if self.baseline_idx is None or self.baseline_t is None:
            raise ValueError('Nenhuma baseline disponivel.')
        if any(self.od_values[ch] is None for ch in ('long', 'trans')):
            raise ValueError('OD desatualizada. Recalcule a OD apos modificar a baseline.')
        i0, i1 = self.baseline_idx
        freq = self.freq_full[i0:i1]
        if not np.any(np.isfinite(freq)):
            raise ValueError('Nao ha calibracao de FP nesta regiao. '
                             'Volte a Dados e ajuste de Airy, ajuste o FP '
                             'abrangendo os conjuntos, e retorne aqui.')
        return extrair_conjunto(
            self.baseline_t, self.od_values['long'], self.od_values['trans'],
            freq, group['inicio'], group['fim'])

    # Limpa as curvas antigas de frequência antes de redesenhar.
    def _clear_detuning_curves(self):
        if not hasattr(self, 'p_det_long'):
            return
        for plot, curve in self.det_curves:
            plot.removeItem(curve)
        self.det_curves.clear()
        self.det_legend_long.clear()
        self.det_legend_trans.clear()

    # Aplica referência e sentido de frequência e desenha os conjuntos calibrados.
    def render_detuning(self, *args):
        if not hasattr(self, 'p_det_long'):
            return
        self._clear_detuning_curves()
        indices = self._group_indices_to_display()
        if not indices:
            self.lbl_det.setText('Nenhum conjunto selecionado. Salve intervalos '
                                 'na aba OD; marque conjuntos para comparacao.')
            return
        if self.result is None:
            self.lbl_det.setText('Calibracao de FP ausente. Ajuste a Airy global '
                                 'na primeira aba ANTES de converter para detuning.')
            return
        ok, erros, datasets = [], [], []
        reference = self.det_reference.value()
        signal_sign = (+1 if self.det_polarity.currentIndex() == 0 else -1)
        # Origem relativa ajustavel, SEM atribuicao de linha isotopica.
        self.p_det_trans.setLabel('bottom', 'Detuning relativo (FP)', units='MHz')
        self.p_det_trans.getAxis('bottom').enableAutoSIPrefix(False)
        for idx in indices:
            g = self.groups[idx]
            try:
                dat = self._prepared_group(g)
                x = dat.detuning(reference, sinal=signal_sign)
                datasets.append(dat)
                for ch, plot, legend in (
                    ('longitudinal', self.p_det_long, self.det_legend_long),
                    ('transversal', self.p_det_trans, self.det_legend_trans)):
                    values = (dat.od_longitudinal if ch == 'longitudinal'
                              else dat.od_transversal)
                    # A exibicao no grafico permanece em ordem crescente
                    # mesmo quando a frequencia diminui com a modulacao.
                    xx = x if signal_sign > 0 else x[::-1]
                    yy = values if signal_sign > 0 else values[::-1]
                    curve = plot.plot(
                        xx, yy, pen=pg.mkPen(g['cor'], width=1.6),
                        connect='finite', name=g['nome'], **self.kw)
                    self.det_curves.append((plot, curve))
                ok.append(f"{g['nome']}: {dat.n_calibrados}/{dat.n_total} "
                          f"(modulação {g.get('sentido_modulacao', 'desconhecido')}; FP {dat.sentido}; {x[0]:.0f} a {x[-1]:.0f} MHz)")
            except ValueError as ex:
                erros.append(f"{g['nome']}: {ex}")
        if self.det_mode.currentIndex() == 2:
            try:
                x, yl, sl, yt, st, cl, ct = media_conjuntos(datasets)
                x = signal_sign * (x - reference)
                for plot, values, nome in (
                        (self.p_det_long, yl, 'Media longitudinal'),
                        (self.p_det_trans, yt, 'Media transversal')):
                    xx = x if signal_sign > 0 else x[::-1]
                    yy = values if signal_sign > 0 else values[::-1]
                    curve = plot.plot(
                        xx, yy, pen=pg.mkPen((245, 245, 245), width=3),
                        connect='finite', name=nome, **self.kw)
                    self.det_curves.append((plot, curve))
                ok.append(f'Media de {len(datasets)} varreduras na faixa comum')
            except ValueError as ex:
                erros.append(f'Media: {ex}')
        if ok:
            self.p_det_long.enableAutoRange()
            self.p_det_trans.enableAutoRange()
        quality = (f'RMS centros: {self.result["rms_mhz"]:.1f} MHz; '
                   f'R2 Airy: {self.result["r2_main"]:.2f}. '
                   if self.result is not None else '')
        if self.result is not None and self.result['r2_main'] < 0.80:
            quality += 'ATENCAO: Airy global ainda com residuos relevantes. '
        self.lbl_det.setText(
            quality + (' | '.join(ok) if ok else 'Nenhum grupo pode ser mostrado. ') +
            (('  AVISOS: ' + ' | '.join(erros)) if erros else '') +
            f'  Origem relativa FP = {reference:.2f} MHz. '
            'ATENCAO: zero ainda nao corresponde ao 174Yb.')

    def go_to_fit_from_detuning(self):
        """Abre o Fit mantendo o conjunto atualmente destacado em Detuning."""
        group = self._current_group()
        self.tabs.setCurrentWidget(self.tab_fit_yb)
        # A troca de aba chama on_show via currentChanged e preenche a lista.
        if group is not None:
            pos = self.tab_fit_yb.group_combo.findData(group['id'])
            if pos >= 0:
                self.tab_fit_yb.group_combo.setCurrentIndex(pos)

    # Abre a página de conjuntos e atualiza os espectros em frequência.
    def show_detuning(self):
        self.tabs.setCurrentWidget(self.tab_detuning)
        self.render_detuning()

    # Remove o conjunto escolhido e atualiza a lista e os gráficos.
    def remove_group(self):
        idx = self.groups_list.currentRow()
        if not 0 <= idx < len(self.groups):
            return
        self.groups.pop(idx)
        self.groups_list.blockSignals(True)
        try:
            self.groups_list.takeItem(idx)
            if self.groups:
                self.groups_list.setCurrentRow(min(idx, len(self.groups)-1))
        finally:
            self.groups_list.blockSignals(False)
        self.render_detuning()

    # Mostra na página de OD o intervalo temporal do conjunto selecionado.
    def jump_to_od_group(self):
        g = self._current_group()
        if g is None:
            return
        self._set_od_region((g['inicio'], g['fim']))
        self.tabs.setCurrentWidget(self.tab_od)

    # Prepara o conjunto calibrado e seus metadados para exportação.
    # --------------------------------------------------------------------
    # EXPORTAÇÃO DOS CONJUNTOS CALIBRADOS
    # --------------------------------------------------------------------
    def _dataset_for_index(self, i):
        g = self.groups[i]
        dat = self._prepared_group(g)
        direction = +1 if self.det_polarity.currentIndex() == 0 else -1
        ds = from_calibrated(g, dat, self.det_reference.value(), direction)
        ds.arquivo_run = self.path.stem if self.path else ''
        ds.heat_pulse_duration_ms = self.heat['heat_pulse_duration_ms']
        ds.heat_pulse_voltage_V = self.heat['heat_pulse_voltage_V']
        return ds

    # Salva um único conjunto calibrado em CSV.
    def export_selected_group(self):
        i = self.groups_list.currentRow()
        if not 0 <= i < len(self.groups):
            QtWidgets.QMessageBox.information(self, 'Exportar', 'Selecione um conjunto.')
            return
        target, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, 'Salvar conjunto individual',
            str((self.path.parent if self.path else Path.cwd()) /
                filename_for_group(self.groups[i])), 'CSV (*.csv)')
        if not target:
            return
        try:
            path = Path(target).with_suffix('.csv')
            path.write_text(to_csv(self._dataset_for_index(i)), encoding='utf-8-sig')
        except (OSError, ValueError) as exc:
            QtWidgets.QMessageBox.warning(self, 'Erro ao salvar', str(exc))
            return
        self.lbl_det.setText(f'Conjunto salvo em {path.name}. Pode ser importado diretamente no Fit.')

    # Salva os conjuntos marcados como CSVs independentes.
    def export_groups(self):
        indices = [i for i in range(len(self.groups))
                   if self.groups_list.item(i).checkState() == CHECKED]
        if not indices:
            QtWidgets.QMessageBox.information(self, 'Exportar', 'Marque conjuntos para exportar.')
            return
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, 'Pasta para CSVs individuais', str(self.path.parent if self.path else Path.cwd()))
        if not folder:
            return
        exported, errors = [], []
        for i in indices:
            try:
                out = Path(folder) / filename_for_group(self.groups[i])
                out.write_text(to_csv(self._dataset_for_index(i)), encoding='utf-8-sig')
                exported.append(out.name)
            except (OSError, ValueError) as exc:
                errors.append(f"{self.groups[i]['nome']}: {exc}")
        QtWidgets.QMessageBox.information(
            self, 'Exportação de conjuntos',
            f'{len(exported)} CSV(s) salvos separadamente.' +
            ('\nErros:\n' + '\n'.join(errors) if errors else ''))

    # Empacota todos os conjuntos e seus metadados em ZIP.
    def export_all_groups_zip(self):
        if not self.groups:
            QtWidgets.QMessageBox.information(self, 'Exportar', 'Não há conjuntos salvos.')
            return
        target, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, 'Exportar todos os conjuntos em ZIP',
            str((self.path.parent if self.path else Path.cwd()) /
                (f'{self.path.stem}_conjuntos.zip' if self.path else 'conjuntos_yb.zip')),
            'ZIP (*.zip)')
        if not target:
            return
        entries, errors = [], []
        for i, group in enumerate(self.groups):
            try:
                entries.append((filename_for_group(group), self._dataset_for_index(i)))
            except ValueError as exc:
                errors.append(f"{group['nome']}: {exc}")
        if errors:
            QtWidgets.QMessageBox.warning(self, 'ZIP não gerado',
                'Alguns conjuntos não estão válidos. Recalcule OD / FP:\n' + '\n'.join(errors))
            return
        try:
            export_zip(Path(target).with_suffix('.zip'), entries, {
                'arquivo_RUN': str(self.path) if self.path is not None else None,
                **self.heat,
                'referencia_FP_MHz': self.det_reference.value(),
                'polaridade_FP': self.det_polarity.currentText(),
                'observacao': 'O detuning em cada CSV já contém origem e polaridade aplicadas.'})
        except (OSError, ValueError) as exc:
            QtWidgets.QMessageBox.warning(self, 'Erro no ZIP', str(exc))
            return
        self.lbl_det.setText(f'{len(entries)} conjuntos individuais armazenados no ZIP.')


# Inicializa a interface anterior, mantida apenas para comparação.
def legacy_main():
    app = QtWidgets.QApplication(sys.argv)
    apply_dark_theme(app)
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    try:
        window = Analyzer(path)
    except (OSError, UnicodeError, ValueError) as ex:
        QtWidgets.QMessageBox.critical(None, 'Falha ao abrir RUN', str(ex))
        return
    window.show()
    install_spinbox_arrows(window)
    sys.exit(app.exec() if hasattr(app, 'exec') else app.exec_())


# ============================================================================
# Nova interface: menu lateral, página inicial e estilo
# ============================================================================

# Camada de apresentação: não modifica as equações ou o motor de ajuste.
# Base: janela e aba de ajuste da distribuição completa de 02/12/2026.

STYLE = """
QWidget#studioShell { background: #101725; }
QFrame#studioNavigation { background: #131e30; border-right: 1px solid #334158; }
QLabel#studioBrand { color: #F1F6FF; font-size: 21px; font-weight: 700; }
QLabel#studioSection { color: #A8BBD4; font-size: 11px; font-weight: 600; }
QLabel#studioTitle { color: #F1F6FF; font-size: 23px; font-weight: 700; }
QLabel#studioDescription { color: #B6C6DC; font-size: 13px; }
QFrame#studioHeader { background: #101725; border-bottom: 1px solid #29374D; }
QPushButton#studioNav { text-align: left; padding: 8px 10px; border: 1px solid transparent;
    background: transparent; color: #C9D7EB; border-radius: 6px; min-height: 25px; }
QPushButton#studioNav:hover { background: #24344D; border-color: #3B506D; }
QPushButton#studioNav:checked { background: #224568; border-color: #427DAA; color: #FFFFFF; }
QPushButton#studioNav:disabled { color: #7789A2; background: transparent; }
QPushButton#studioPrimary { background: #17649A; color: #FFFFFF; border: 1px solid #4C96CA;
    font-weight: 600; padding: 7px 12px; }
QPushButton#studioPrimary:hover { background: #237DB9; }
QPushButton#studioPrimary:disabled { background: #25364B; color: #8293AA; border-color: #34455E; }
QFrame#studioCard { background: #192538; border: 1px solid #33455F; border-radius: 9px; }
QFrame#studioCard QLabel { background: transparent; }
QAbstractSpinBox, QDoubleSpinBox, QSpinBox, QAbstractSpinBox QLineEdit {
    color: #F4F8FF; background-color: #0F1B2C; selection-color: #FFFFFF;
    selection-background-color: #346DAD; }
QAbstractSpinBox QLineEdit { border: 0; padding: 0; }
QAbstractSpinBox:disabled, QAbstractSpinBox QLineEdit:disabled { color: #98A9C0; }
QLineEdit, QComboBox { color: #F4F8FF; selection-color: #FFFFFF; }
QComboBox QAbstractItemView { color: #F4F8FF; background: #17243A;
    selection-background-color: #346DAD; selection-color: #FFFFFF; }
QTabWidget::pane { border: 0; }
"""


def apply_studio_theme(app):
    """Fusion reduz diferenças entre estilos nativos; não desativa HiDPI do Qt."""
    app.setStyle('Fusion')
    pal = QtGui.QPalette()
    roles = getattr(QtGui.QPalette, 'ColorRole', QtGui.QPalette)
    for key, value in {
        'Window': '#101725', 'WindowText': '#E6EFFB', 'Base': '#0F1B2C',
        'AlternateBase': '#192538', 'Text': '#F4F8FF', 'Button': '#26334B',
        'ButtonText': '#E6EFFB', 'Highlight': '#346DAD', 'HighlightedText': '#FFFFFF',
        'ToolTipBase': '#283E57', 'ToolTipText': '#FFFFFF', 'Link': '#7BBEFF',
    }.items():
        pal.setColor(getattr(roles, key), QtGui.QColor(value))
    groups = getattr(QtGui.QPalette, 'ColorGroup', QtGui.QPalette)
    for role in ('Text', 'WindowText', 'ButtonText'):
        pal.setColor(groups.Disabled, getattr(roles, role), QtGui.QColor('#98A9C0'))
    app.setPalette(pal)
    font = app.font()
    font.setPointSize(10)
    app.setFont(font)
    app.setStyleSheet(app.styleSheet() + '\n' + STYLE)


# Cria rótulo com quebra de linha e identificação opcional para o tema.
def label(text, name=None):
    w = QtWidgets.QLabel(text)
    if name:
        w.setObjectName(name)
    w.setWordWrap(True)
    return w


# Aplica o estilo de ação principal ao botão fornecido.
def primary(button):
    button.setObjectName('studioPrimary')
    return button


class StudioWindow(Analyzer):
    """Envolve as páginas existentes sem duplicar o estado científico do Analyzer."""
    # Reaproveita as páginas de análise e instala a navegação e os controles simplificados.
    def __init__(self, path=None):
        super().__init__(path)
        self._studio_pages = {}
        self._studio_buttons = {}
        self._configure_fit()
        self._reflow_raw_controls()
        self._build_shell()
        screen = QtWidgets.QApplication.primaryScreen()
        if screen is not None:
            area = screen.availableGeometry()
            self.resize(min(1450, int(area.width() * .95)),
                        min(900, int(area.height() * .91)))
            if area.width() < 1200:
                self.toggle_nav.setChecked(False)
        self._sync_navigation()

    # Impõe os dois canais e o modelo físico; preserva os controles e o cache da prévia.
    def _configure_fit(self):
        fit = self.tab_fit_yb
        # Estes widgets continuam existindo, pois o motor legado consulta seus estados.
        # Não é oferecida escolha de canais/offsets nem o modelo de picos livres.
        for name, checked in (('use_long', True), ('use_trans', True), ('allow_offset', False)):
            widget = getattr(fit, name)
            widget.setChecked(checked)
            widget.hide()
            widget.setEnabled(False)
        for name in ('btn_gauss_trans',):
            w = getattr(fit, name, None)
            if w is not None:
                w.hide()
                w.setEnabled(False)
        # Espelhamento é uma convenção de frequência, não um perfil físico.
        # Nesta UI a polaridade é controlada no detuning; o espelhamento extra fica desligado.
        mirror = getattr(fit, 'btn_mirror_preview', None)
        if mirror is not None:
            mirror.setChecked(False)
            mirror.hide()
            mirror.setEnabled(False)
        fit.btn_fit.setText('Ajustar os dois espectros')
        primary(fit.btn_fit)
        fit.btn_preview.setText('Atualizar prévia')
        fit.chk_show_preview.setText('Mostrar prévia')
        fit.btn_recalculate_amplitude.setText('Recalcular amplitudes')
        # Reutiliza o botão e sua conexão original, junto dos campos A.
        amp_form = fit.preview_amp_long.parentWidget().layout()
        if isinstance(amp_form, QtWidgets.QFormLayout):
            amp_form.addRow(fit.btn_recalculate_amplitude)
        fit.profile_combo.setToolTip('O perfil muda a forma das linhas. As transições e a geometria permanecem iguais.')
        # Mantém o cache de amplitudes existente e os callbacks de prévia originais.
        for name, tip in {
            'nu0': 'Referência 174Yb no eixo relativo. Valor inicial para a otimização.',
            'sigma_t': 'Largura gaussiana inicial do espectro transversal; determina T transversal.',
            'sigma_l': 'Largura gaussiana inicial do espectro longitudinal; determina T longitudinal.',
            'dw': 'Módulo do deslocamento Doppler longitudinal; determina o módulo da velocidade.',
            'preview_amp_long': 'Escala da prévia longitudinal. Não fixa a amplitude do ajuste final.',
            'preview_amp_trans': 'Escala da prévia transversal. Não fixa a amplitude do ajuste final.',
        }.items():
            w = getattr(fit, name, None)
            if w is not None:
                w.setToolTip(tip)
        fit.panels.widget(0).setMinimumWidth(390)
        fit.panels.widget(1).setMinimumWidth(520)
        fit.panels.setSizes([430, 930])
        fit.layout().insertWidget(1, label(
            'Modelo obrigatório: estrutura isotópica/hiperfina + Doppler longitudinal. '
            'Ajuste conjunto de T longitudinal, T transversal e |v|. '
            'Os controles da prévia são valores iniciais, não parâmetros fixos.',
            'studioDescription'))

    # Distribui os controles em duas linhas para liberar largura de tela.
    def _reflow_raw_controls(self):
        # Divide a barra longa de controles em duas linhas para telas menores.
        layout = self.tab_signals.layout()
        for name in ('btn_baseline', 'btn_export_raw', 'btn_print_raw', 'btn_fp_average'):
            w = getattr(self, name, None)
            if w is not None:
                layout.removeWidget(w)
                # removeWidget no layout raiz não percorre layouts filhos no Qt.
                for i in range(layout.count()):
                    sub = layout.itemAt(i).layout()
                    if sub is not None:
                        sub.removeWidget(w)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.btn_baseline)
        for name in ('btn_fp_average', 'btn_export_raw', 'btn_print_raw'):
            w = getattr(self, name, None)
            if w is not None:
                row.addWidget(w)
        row.addStretch(1)
        layout.insertLayout(1, row)
        primary(self.btn_fit)
        self.btn_fit.setText('Calibrar Fabry–Perot')
        self.btn_baseline.setText('Continuar para baseline →')
        self.chk_long.setText('Longitudinal')
        self.chk_trans.setText('Transversal')

    # Cria o menu lateral, cabeçalho contextual e estrutura de páginas reutilizadas.
    def _build_shell(self):
        # Adiciona início ao final para preservar índices das páginas legadas.
        home = self._home_page()
        self.tabs.addTab(home, 'Início')
        self.home = home
        specs = [
            (home, 'Início', 'Bem-vindo ao Yb Studio', 'Abra uma RUN ou importe um conjunto espectral já calibrado.'),
            (self.tab_signals, '01  Dados e calibração', 'Dados experimentais e Fabry–Perot', 'Calibre usando a RUN inteira. Arraste a faixa azul ou digite os tempos para selecionar os APDs.'),
            (self.tab_baseline, '02  Baseline', 'Correção da baseline', 'Revise a referência dos dois canais antes de calcular a densidade óptica.'),
            (self.tab_od, '03  Densidade óptica', 'Densidade óptica (OD)', 'Inspecione os dois canais e salve os intervalos de interesse para análise.'),
            (self.tab_detuning, '04  Frequência', 'Conjuntos em frequência', 'Confira os conjuntos, a origem e o sentido físico da frequência antes do ajuste.'),
            (self.tab_fit_yb, '05  Ajuste e resultados', 'Ajuste espectroscópico', 'Escolha Gaussiana ou Voigt, ajuste a prévia e execute o fit conjunto. Revise a qualidade antes de exportar.'),
            (self.tab_simulacao, 'Simulação', 'Simulação teórica', 'Explore o modelo do Yb independentemente de dados experimentais.'),
            (self.tab_matrix, 'Crescimento da matriz', 'Crescimento da matriz', 'Analise os dados de crescimento da matriz.'),
        ]
        old = self.takeCentralWidget()
        if old is not self.tabs:
            raise RuntimeError('A estrutura da janela original não corresponde à versão esperada.')
        self.tabs.tabBar().hide()
        shell = QtWidgets.QWidget()
        shell.setObjectName('studioShell')
        outer = QtWidgets.QHBoxLayout(shell)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.nav = QtWidgets.QFrame()
        self.nav.setObjectName('studioNavigation')
        self.nav.setMinimumWidth(185)
        self.nav.setMaximumWidth(220)
        navbox = QtWidgets.QVBoxLayout(self.nav)
        navbox.setContentsMargins(12, 14, 12, 14)
        navbox.setSpacing(5)
        navbox.addWidget(label('Yb Studio', 'studioBrand'))
        navbox.addWidget(label('ESPECTROSCOPIA ATÔMICA', 'studioSection'))
        navbox.addSpacing(12)
        for i, (page, name, title, desc) in enumerate(specs):
            if i == 6:
                navbox.addSpacing(16)
                navbox.addWidget(label('FERRAMENTAS', 'studioSection'))
            b = QtWidgets.QPushButton(name)
            b.setObjectName('studioNav')
            b.setCheckable(True)
            b.setToolTip(desc)
            b.clicked.connect(lambda checked=False, p=page: self._navigate(p))
            self._studio_buttons[page] = b
            self._studio_pages[page] = (title, desc)
            navbox.addWidget(b)
        navbox.addStretch(1)
        navbox.addWidget(label('Interface experimental · 0.2', 'studioSection'))
        outer.addWidget(self.nav)
        body = QtWidgets.QWidget()
        col = QtWidgets.QVBoxLayout(body)
        col.setContentsMargins(10, 7, 10, 7)
        col.setSpacing(6)
        header = QtWidgets.QFrame()
        header.setObjectName('studioHeader')
        head = QtWidgets.QHBoxLayout(header)
        head.setContentsMargins(5, 4, 5, 9)
        texts = QtWidgets.QVBoxLayout()
        texts.setSpacing(3)
        self.heading = label('', 'studioTitle')
        self.description = label('', 'studioDescription')
        texts.addWidget(self.heading)
        texts.addWidget(self.description)
        head.addLayout(texts, 1)
        self.toggle_nav = QtWidgets.QPushButton('Menu')
        self.toggle_nav.setCheckable(True)
        self.toggle_nav.setChecked(True)
        self.toggle_nav.toggled.connect(self.nav.setVisible)
        head.addWidget(self.toggle_nav)
        col.addWidget(header)
        col.addWidget(self.tabs, 1)
        outer.addWidget(body, 1)
        self.setCentralWidget(shell)
        self.tabs.currentChanged.connect(self._sync_navigation)
        # A importação de CSV/ZIP pode habilitar a aba diretamente no código legado.
        # Sincroniza estados do menu mesmo sem troca de aba.
        self._nav_timer = QtCore.QTimer(self)
        self._nav_timer.setInterval(250)
        self._nav_timer.timeout.connect(self._sync_navigation)
        self._nav_timer.start()
        self.tabs.setCurrentWidget(self.tab_signals if self.has_run else home)

    # Monta as três entradas de trabalho: RUN, conjuntos calibrados e simulação.
    def _home_page(self):
        page = QtWidgets.QWidget()
        outer = QtWidgets.QVBoxLayout(page)
        outer.setContentsMargins(18, 14, 18, 14)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll)
        content = QtWidgets.QWidget()
        scroll.setWidget(content)
        layout = QtWidgets.QVBoxLayout(content)
        layout.addWidget(label('Comece sua análise', 'studioTitle'))
        layout.addWidget(label('Escolha uma das três entradas abaixo. Os dados e cálculos permanecem nos módulos existentes.', 'studioDescription'))
        for title, desc, action, callback in (
            ('Nova análise experimental', 'Abra um arquivo RUN para calibrar o Fabry–Perot, selecionar o intervalo, calcular baseline e OD.', 'Abrir RUN…', self.open_run_dialog),
            ('Ajustar espectros calibrados', 'Importe um conjunto CSV ou ZIP do Yb Studio e vá diretamente ao ajuste de OD.', 'Importar conjunto…', self.tab_fit_yb.import_dataset),
            ('Explorar o modelo físico', 'Simule a estrutura do Yb e os efeitos de largura e deslocamento Doppler, sem abrir uma RUN.', 'Abrir simulação', lambda: self._navigate(self.tab_simulacao)),
        ):
            card = QtWidgets.QFrame()
            card.setObjectName('studioCard')
            box = QtWidgets.QVBoxLayout(card)
            box.setContentsMargins(15, 12, 15, 12)
            box.addWidget(label(title, 'pageTitle'))
            box.addWidget(label(desc, 'studioDescription'))
            b = primary(QtWidgets.QPushButton(action))
            b.clicked.connect(callback)
            box.addWidget(b)
            layout.addWidget(card)
        layout.addWidget(label('Dica: use a roda do mouse para dar zoom. Arraste a faixa de seleção para escolher os intervalos, e use os botões de cada etapa para preparar a próxima.', 'studioDescription'))
        layout.addStretch(1)
        return page

    # Navega somente para páginas habilitadas no estado atual da análise.
    def _navigate(self, page):
        idx = self.tabs.indexOf(page)
        if idx >= 0 and self.tabs.isTabEnabled(idx):
            self.tabs.setCurrentIndex(idx)
        self._sync_navigation()

    # Mantém a página inicial disponível mesmo quando não há RUN aberta.
    def _set_run_tabs_available(self, loaded):
        super()._set_run_tabs_available(loaded)
        if hasattr(self, 'home'):
            self.tabs.setTabEnabled(self.tabs.indexOf(self.home), True)
            self._sync_navigation()

    # Sincroniza estados dos botões, título e descrição da página ativa.
    def _sync_navigation(self, *args):
        if not hasattr(self, 'heading'):
            return
        page = self.tabs.currentWidget()
        for w, b in self._studio_buttons.items():
            idx = self.tabs.indexOf(w)
            b.setEnabled(idx >= 0 and self.tabs.isTabEnabled(idx))
            b.setChecked(w is page)
        if page in self._studio_pages:
            title, desc = self._studio_pages[page]
            if self.heading.text() != title:
                self.heading.setText(title)
                self.description.setText(desc)


# ============================================================================
# Inicialização do aplicativo
# ============================================================================

# Entrada da nova interface do Yb Studio. Reutiliza o Analyzer original.
#
# Executar na raiz do novo repositório: python studio.py [RUN.txt]


# Cria QApplication, aplica tema, abre a janela e inicia o loop de eventos Qt.
def main():
    # Modo opcional de comparação sem um segundo arquivo de entrada.
    if "--legacy" in sys.argv[1:]:
        sys.argv.remove("--legacy")
        return legacy_main()
    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName('Yb Studio')
    app.setApplicationVersion('0.2-compact')
    apply_dark_theme(app)
    apply_studio_theme(app)
    try:
        window = StudioWindow(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
    except (OSError, UnicodeError, ValueError, AttributeError, ImportError, RuntimeError) as exc:
        QtWidgets.QMessageBox.critical(None, 'Não foi possível iniciar',
            f'{exc}\n\nVerifique se todos os arquivos do pacote estão na mesma pasta e se as dependências foram instaladas.')
        return 1
    window.show()
    install_spinbox_arrows(window)
    return app.exec() if hasattr(app, 'exec') else app.exec_()


if __name__ == '__main__':
    sys.exit(main())
