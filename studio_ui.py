"""Camada de apresentação: não modifica as equações ou o motor de ajuste.
Compatibilidade alvo: gui.py completo de 02/12/2026 e FitYbTab de 01/12/2026.
"""
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets
from gui import Analyzer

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


def label(text, name=None):
    w = QtWidgets.QLabel(text)
    if name:
        w.setObjectName(name)
    w.setWordWrap(True)
    return w


def primary(button):
    button.setObjectName('studioPrimary')
    return button


class StudioWindow(Analyzer):
    """Envolve as páginas existentes sem duplicar o estado científico do Analyzer."""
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
        fit.btn_recalculate_amplitude.setText('Reestimar amplitudes da prévia')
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
        fit.panels.widget(0).setMinimumWidth(310)
        fit.panels.widget(1).setMinimumWidth(300)
        fit.panels.setSizes([400, 950])
        fit.layout().insertWidget(1, label(
            'Modelo obrigatório: estrutura isotópica/hiperfina + Doppler longitudinal. '
            'Ajuste conjunto de T longitudinal, T transversal e |v|. '
            'Os controles da prévia são valores iniciais, não parâmetros fixos.',
            'studioDescription'))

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
        navbox.addWidget(label('Interface experimental · 0.1', 'studioSection'))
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

    def _navigate(self, page):
        idx = self.tabs.indexOf(page)
        if idx >= 0 and self.tabs.isTabEnabled(idx):
            self.tabs.setCurrentIndex(idx)
        self._sync_navigation()

    def _set_run_tabs_available(self, loaded):
        super()._set_run_tabs_available(loaded)
        if hasattr(self, 'home'):
            self.tabs.setTabEnabled(self.tabs.indexOf(self.home), True)
            self._sync_navigation()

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
