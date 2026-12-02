# Yb Studio — versão 0.2 compacta

Aplicativo de análise espectroscópica de itérbio. Distribuição independente,
baseada em **Yb_Studio_Interface_v0.1_Completo.zip**, reorganizada de 17 para
4 módulos Python, sem mudanças nas equações, parâmetros ou algoritmos de ajuste.
A interface é a mesma da versão 0.1, com navegação lateral e prévia interativa.

## Instalação (Windows)

Extraia o ZIP em uma pasta nova. Abra o terminal do VS Code nessa pasta.
Recomenda-se Python 3.11 ou 3.12 e ambiente virtual exclusivo:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe studio.py
```

Se as dependências já estiverem instaladas no ambiente ativo:

```powershell
python studio.py
```

Para abrir uma aquisição diretamente: `python studio.py "C:\dados\RUN_02819.txt"`.
O modo de comparação `python studio.py --legacy` mantém a interface anterior,
sem exigir um arquivo de inicialização adicional. A entrada normal é `studio.py`.

## Organização do código

| Arquivo | Responsabilidade |
| --- | --- |
| `studio.py` | Interface gráfica, páginas da análise, simulação, prévia, resultados, tema, navegação e inicialização. |
| `processing.py` | Calibração de Fabry–Perot, modulação, baseline, OD e conjuntos em detuning. |
| `physics.py` | Constantes, estrutura isotópica/hiperfina, perfis Gaussiano/Voigt, conversões físicas, prévia e otimização. |
| `data_io.py` | Leitura de RUN e metadados, importação e exportação CSV/ZIP e relatórios PNG. |
| `requirements.txt` | Dependências necessárias. |
| `README.md` | Guia de instalação, arquitetura e uso. |
| `.gitignore` | Evita versionar dados experimentais e arquivos temporários por acidente. |

Os arquivos Python contêm seções identificadas, explicações físicas e comentários
em português nas funções, classes e etapas importantes. Docstrings e comentários
originais foram preservados, com atualização de referências antigas de módulos.
Os imports são estáticos; não há extração de módulos escondidos ou execução de
código empacotado via `exec`. A interface é o maior arquivo, pois reúne as páginas
antes separadas. A separação em quatro módulos mantém os cálculos acessíveis sem Qt.

### Correspondência com a versão 0.1

- `studio.py`: incorpora `gui.py`, `studio_ui.py`, `simulation.py`, `fit_tab.py`, `matrix_tab.py` e o ponto de entrada anterior.
- `processing.py`: incorpora `fitting.py`, `apd_modulation.py`, `baseline.py`, `od.py` e `detuning.py`.
- `physics.py`: incorpora `model.py` e `spectral_fit.py`.
- `data_io.py`: incorpora `run_io.py`, `dataset_io.py`, `raw_image.py` e `fit_image.py`.

Scripts externos que importavam os módulos antigos devem passar a importar as
funções do módulo consolidado correspondente. Os dois leitores RUN originais
foram mantidos, com um alias para distinguir o leitor da matriz do leitor da
janela. As duas funções privadas `_number` tinham assinaturas distintas; a de
relatórios foi renomeada para `_format_report_number`.

## Fluxo da análise

1. Abra a RUN e calibre o FP (usa toda a aquisição).
2. Selecione o intervalo dos APDs arrastando a faixa gráfica ou digitando os tempos.
3. Revise a correção de modulação e a baseline dos dois canais; calcule OD.
4. Salve os conjuntos de interesse e confira o eixo de frequência, origem e polaridade.
5. Escolha Gaussiana ou Voigt, configure os valores iniciais e compare a prévia.
6. Edite ou use **Recalcular amplitudes**; as amplitudes permanecem constantes ao
   variar os demais parâmetros da prévia até a próxima edição ou recálculo explícito.
7. Execute **Ajustar os dois espectros**, revise os resultados e exporte.

Também é possível importar CSV/ZIP calibrados sem abrir uma RUN. Simulação e
crescimento da matriz continuam disponíveis como ferramentas independentes.

## Modelo físico

Na nova interface, estrutura isotópica/hiperfina e Doppler longitudinal são
obrigatórios, com ajuste conjunto dos dois canais. O usuário escolhe o perfil,
não quais parâmetros ficam livres. A referência ν₀, σ longitudinal, σ transversal
e módulo do Doppler longitudinal são ajustados; amplitudes são calculadas pelo
motor original. O offset residual fica desligado. O Doppler médio transversal
permanece fixo em zero (não é medida de uma velocidade transversal). No Voigt,
a HWHM lorentziana fixa é 14,565 MHz. O módulo da velocidade não distingue o
sentido do movimento dos átomos na geometria co/contra. As temperaturas são
cinéticas equivalentes ao alargamento gaussiano Doppler, não estimativas de
incerteza sistemática. O zero da calibração FP não é uma referência atômica absoluta.

## Validação desta reorganização

- Compilação de todos os quatro módulos Python.
- Importação dos três módulos que não dependem de Qt.
- Comparação dos resultados originais e compactos para ajustes Gaussiano e Voigt
  com dados sintéticos: mesmas curvas, parâmetros e resultados físicos.
- Verificação do congelamento e recálculo das amplitudes da prévia.
- Leitura de RUN real com 30.000 amostras e oito canais e comparação da calibração
  FP, baseline automática/manual, OD e frequência de modulação.
- Comparação da extração de conjunto e CSV; teste de importação/exportação ZIP e PNG.
- Comparação estrutural de funções e classes antes/depois, exceto alterações
  intencionais de nomes privados, imports e inicialização.

**Limitações:** não foi executada a interface gráfica, pois Qt/PyQtGraph não estão
instalados no ambiente de validação. É necessário testar no Windows, sobretudo
campos numéricos, navegação, escalas de tela e integração das etapas. Esta é uma
compactação estrutural, não uma otimização de tempo de execução. O fit segue
síncrono e usa todo o conjunto selecionado; o zoom em frequência sozinho não
restringe o intervalo numérico do ajuste. Não inclui dados RUN, notebook, `.exe`
ou bibliotecas de terceiros. O empacotamento Windows continua como etapa futura.
