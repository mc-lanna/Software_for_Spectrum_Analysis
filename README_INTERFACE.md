# Yb Studio — Interface 0.1

Primeira iteração da nova interface para uso em um repositório independente.
Esta entrega é uma **camada de apresentação**, não uma distribuição autônoma.
Foi escrita para a arquitetura completa do Yb Studio de 01–02/12/2026
(`gui.py` com `Analyzer`, `fit_tab.py` com `FitYbTab`, `model.py`,
`spectral_fit.py`, `baseline.py`, `od.py`, `detuning.py` e demais módulos).
O `gui.py` antigo de 117 linhas, sozinho, não atende a essa interface.

## Instalação

1. Copie a versão completa e funcional do seu repositório atual para um novo
   diretório/repositório GitHub. Preserve os módulos e o arquivo de dependências.
2. Extraia **studio.py**, **studio_ui.py** e este README para a raiz, ao lado
   de `gui.py`. Nenhum arquivo original precisa ser sobrescrito.
3. No ambiente Python em que o Yb Studio atual já funciona, execute:

   ```powershell
   python studio.py
   ```

   Para abrir diretamente um arquivo de aquisição:

   ```powershell
   python studio.py "C:\dados\RUN_02819.txt"
   ```

   `python gui.py` continua abrindo a interface antiga.

Caso use um ambiente novo, instale o `requirements.txt` do seu repositório
original. Não alteramos as versões do Qt, numpy, scipy, lmfit ou PyQtGraph.
Recomendação: após validar no Windows, registre a versão do Python e as
versões instaladas em um arquivo de dependências reproduzível.

## Fluxo da nova interface

Início → Dados e calibração → Baseline → Densidade óptica → Frequência → Ajuste e resultados.
A simulação e o crescimento de matriz continuam disponíveis separadamente.
O menu lateral pode ser recolhido para ampliar a área de gráficos.
Use os botões de transição nas páginas para preparar os dados da próxima etapa;
o menu lateral navega entre as páginas sem recalcular resultados.
As etapas dependentes de RUN seguem o habilitamento da versão original.
Importar conjunto CSV/ZIP permite entrar diretamente no ajuste.

## Regras físicas da interface de ajuste

- O modelo existente de transições isotópicas/hiperfinas é preservado.
- Ambos os canais são usados no ajuste conjunto, sem caixas de escolha.
- Os parâmetros não lineares da implementação consultada são ν0 compartilhado,
  σ longitudinal, σ transversal e módulo do deslocamento Doppler longitudinal.
- As amplitudes são tratadas pelo motor original; o offset residual fica
  desligado (padrão original).
- Doppler médio transversal fixo em zero, conforme a versão consultada.
  Não há estimativa independente de velocidade transversal.
- Os perfis disponíveis são Gaussiana e Voigt. A largura lorentziana segue
  as constantes internas do modelo original.
- O ajuste de picos livres não aparece na nova UI; o espelhamento adicional
  do modelo também não aparece e fica desligado. O controle de polaridade
  experimental permanece disponível no detuning e na aba de fit.
- A prévia conserva seus controles, amplitudes e rotina de atualização.
  As amplitudes editadas na prévia não são impostas ao ajuste final.
- Não são alterados `model.py`, `spectral_fit.py`, `fitting.py` ou as rotinas
  de calibração, baseline, OD e exportação. As atualizações já presentes no
  repositório (incluindo seleção de intervalo de fit, se instalada) continuam lá.

## Visual e portabilidade

Tema Fusion, paleta explícita para texto, fundo e seleção de campos numéricos,
mais estilos do Qt para os editores de spinbox. As setas personalizadas do
projeto são reutilizadas. Mantém os layouts e escalonamento HiDPI do Qt.
A barra de ações da primeira página é dividida em duas linhas. A área de
prévia e parâmetros conserva o redimensionamento por splitter.
A janela inicia proporcional à área útil do monitor.

## Validação local antes de publicar

- [ ] Abrir sem argumentos: página inicial; nenhuma RUN fictícia carregada.
- [ ] Abrir RUN válida e testar zoom, faixa azul e intervalos numéricos.
- [ ] Calibrar FP e comparar resultados com `python gui.py` usando os mesmos valores.
- [ ] Calcular baseline/OD, salvar conjunto e abrir a etapa de ajuste.
- [ ] Alterar ν0, larguras e Doppler na prévia; confirmar que as amplitudes
      permanecem estáveis até reestimar ou editar explicitamente.
- [ ] Ajustar Gaussiana e Voigt; comparar os resultados com o GUI original
      usando ambos os canais, offset desligado e espelhamento desligado.
- [ ] Conferir resultados de temperatura longitudinal e transversal, velocidade
      longitudinal e indicadores de qualidade; exportar CSV/JSON e PNG.
- [ ] Importar conjunto externo CSV/ZIP sem RUN aberta.
- [ ] Testar os campos numéricos e setas em escalas do Windows 100%, 125%, 150%.
- [ ] Testar monitor 1366×768 e Full HD, com menu lateral recolhido e expandido.

## Limitações desta entrega

O pacote completo mais recente foi localizado, mas não foi possível recuperar
seus bytes neste ambiente. A camada foi desenvolvida a partir das versões de
`gui.py`, `fit_tab.py` e `spectral_fit.py` consultáveis. A sintaxe dos arquivos
novos foi validada. A integração Qt e a execução gráfica não foram testadas:
o ambiente de criação não possui Qt, PyQtGraph ou lmfit instalados.
Diferenças entre o repositório local e os módulos consultados podem exigir
pequenos ajustes de compatibilidade. A janela não é um executável, e os fits
continuam usando o mecanismo síncrono original. Não há alteração de licença,
publicação no GitHub nem inclusão automática dos dados experimentais.
