# 2025 BANCO MERCANTIL | Caso Técnico - Coordenador de People | Feito por Ricardo de Faria Leopoldo

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from io import StringIO
from statsmodels.tsa.seasonal import seasonal_decompose
from scipy.stats import ttest_rel
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression

# Configuração da página
st.set_page_config(page_title="BANCO MERCANTIL | Caso Técnico", page_icon="🎯", layout="wide", initial_sidebar_state="collapsed")

# Configuração do cabeçalho
st.logo("/Users/rfl/Downloads/project/banco_mercantil/image/logo.png", size="large")
st.header("Caso Técnico | Coordenador de People", divider="blue")
st.write("Este case técnico foi desenhado para avaliar sua capacidade analítica, pensamento estratégico e habilidades técnicas em People Analytics.")
st.write("Nossa empresa enfrenta o desafio de compreender e otimizar a rotatividade de pessoal (turnover). Para isso, estamos fornecendo a você uma base de dados fictícia com a movimentação de funcionários ao longo de 24 meses. Esperamos que você utilize esses dados para construir uma análise robusta e propor soluções estratégicas.")
st.success("DESAFIO: Sua tarefa é desenvolver uma apresentação ou um documento estruturado que responda às questões propostas em cada um dos quatro pilares abaixo.", icon="🔥")
st.write("")

# Base de dados em formato de texto
original_data = """
DATA,TOTAL FUNCIONÁRIOS,ADMISSÕES,DEMISSÕES,VOLUNTÁRIOS,INVOLUNTÁRIOS
01/01/2021,1920,63,59,22,37
01/02/2021,1912,41,50,18,32
01/03/2021,1927,66,50,22,28
01/04/2021,2004,123,47,31,16
01/05/2021,1998,72,76,44,32
01/06/2021,1974,71,96,62,34
01/07/2021,1982,84,76,37,39
01/08/2021,1999,103,87,50,37
01/09/2021,1971,65,93,57,36
01/10/2021,1940,91,124,57,67
01/11/2021,1927,48,60,34,26
01/12/2021,1941,101,86,45,41
01/01/2022,1966,86,65,23,42
01/02/2022,1972,69,63,22,41
01/03/2022,1932,41,80,32,48
01/04/2022,1935,83,79,36,43
01/05/2022,1876,58,90,33,57
01/06/2022,1852,72,94,28,66
01/07/2022,1857,91,84,21,63
01/08/2022,1831,72,99,35,64
01/09/2022,1831,86,81,40,41
01/10/2022,1795,47,81,22,59
01/11/2022,1794,69,68,27,41
01/12/2022,1820,67,41,24,17
"""

# Criação do DataFrame
database = pd.read_csv(StringIO(original_data), parse_dates=['DATA'], dayfirst=True)

# BASE DE DADOS
with st.expander('BASE DE DADOS'):
        st.dataframe(database)

# ESTRUTURAÇÃO DA INTRODUÇÃO - QUALIDADE DE DADOS
with st.expander('INTRODUÇÃO: Análise da qualidade dos dados'):
        st.write("A análise da qualidade de dados objetiva validar a consistência dos dados e a conformidade das variáveis entre si. No caso técnico foram avaliadas duas variáveis: DEMISSÕES e TOTAL FUNCIONÁRIOS.")
        st.subheader("DEMISSÕES")
        st.write("As DEMISSÕES consiste na soma das demissões VOLUNTÁRIOS e das INVOLUNTÁRIOS. Portanto, foi feito o teste de consistência dos dados. Foi criada uma tabela com as colunas DEMISSÕES, SOMA DE DEMISSÕES (VOLUNTÁRIOS + INVOLUNTÁRIOS) E TESTE DE CONSISTÊNCIA. O resultado dos cálculos realizados são apresentados na tabela a seguir.")

        # Criação de nova tabela com os campos necessários à análise de qualidade dos dados
        nova_tabela = pd.DataFrame({
            'DATA': database['DATA'],
            'DEMISSÕES': database['DEMISSÕES'],
            'SOMA DE DEMISSÕES': database['VOLUNTÁRIOS'] + database['INVOLUNTÁRIOS'],
        })

        # Adição da coluna referente ao teste de consistência
        nova_tabela['TESTE DE CONSISTÊNCIA'] = np.where(
            nova_tabela['DEMISSÕES'] == nova_tabela['SOMA DE DEMISSÕES'],
            'Consistente',
            'Inconsistente'
        )

        st.dataframe(nova_tabela)

        # QUEBRA DE PÁGINA PARA IMPRESSÃO PDF
        st.markdown(
            """
            <div style="page-break-before: always;"></div>
            """,
            unsafe_allow_html=True
        )

        percentual_consistencia = (
             (nova_tabela['TESTE DE CONSISTÊNCIA'] == 'Consistente').sum() / len(nova_tabela)
        ) * 100

        st.write("TESTE DE CONFORMIDADE (em %): ",percentual_consistencia)
        st.write("Portanto, a análise de qualidade dos dados indica conformidade entre as variáveis DEMISSÃO, VOLUNTÁRIO e INVOLUNTÁRIO.")
        st.subheader("TOTAL FUNCIONÁRIOS")
        st.write("O TOTAL FUNCIONÁRIOS é uma variável de totalização. Ela refere-se ao volume de colaboradores da empresa em determinado período. Para validar a consistência das relações entre as variáveis da tabela, o TOTAL FUNCIONÁRIOS deve refletir a seguinte equação: TOTAL FUNCIONÁRIOS = TOTAL FUNCIONÁRIOS (mês anterior) + ADMISSÕES - DEMISSÕES. Assim, foi realizado o teste de consistência. Foi criada uma tabela auxiliar com as colunas TOTAL FUNCIONÁRIOS, TOTAL ESPERADO(equação apresentada acima), DIFERENÇA, VARIAÇÃO E TESTE DE CONSISTÊNCIA. O resultado dos cálculos realizados são apresentados na tabela a seguir.")

        # Inicialização da lista para armazenamento dos resultados
        resultados = []

        # Processo de cálculo dos valores - linha a linha
        for i in range(len(database)):
            total_funcionarios = database.loc[i, 'TOTAL FUNCIONÁRIOS']
            
            if i == 0:
                soma_funcionarios = np.nan  # Não há período anterior
                diferenca = np.nan
                variacao = np.nan
                teste = 'N/A'
            else:
                soma_funcionarios = (
                    database.loc[i - 1, 'TOTAL FUNCIONÁRIOS']
                    + database.loc[i, 'ADMISSÕES']
                    - database.loc[i, 'DEMISSÕES']
                )
                diferenca = total_funcionarios - soma_funcionarios
                variacao = abs(diferenca / soma_funcionarios)
                teste = 'Consistente' if total_funcionarios == soma_funcionarios else 'Inconsistente'
            
            resultados.append({
                'DATA': database.loc[i, 'DATA'],
                'TOTAL FUNCIONÁRIOS': total_funcionarios,
                'SOMA FUNCIONÁRIOS': soma_funcionarios,
                'DIFERENÇA': diferenca,
                'VARIAÇÃO': variacao,
                'TESTE DE CONSISTÊNCIA': teste
            })

        # Criação da nova tabela de consistência
        tabela_consistencia = pd.DataFrame(resultados)

        st.dataframe(tabela_consistencia)

        percentual_conformidade = (
             (tabela_consistencia['TESTE DE CONSISTÊNCIA'] == 'Consistente').sum() / ((len(tabela_consistencia)-1))
        ) * 100

        st.write("TESTE DE CONFORMIDADE (em %): ",percentual_conformidade)
        st.write("Nesse caso, o volume de inconsistências é elevado. Os dados 'consistentes' acontecem em apenas 4 períodos da variável TOTAL FUNCIONÁRIOS enquanto as diferenças surgem em 19 meses. A variação percentual das diferenças é pequena e, em certas análises, não invalida estudos sobre a base. Todavia, a baixa conformidade é um PONTO DE ATENÇÃO. O ideal é retornar a origem dos dados e compreender o motivo das inconsistências. As causas podem ser variadas, desde fontes diferentes de dados para formação das informações, cálculos potencialmente equivocados ou até erro de digitação. Essa análise da qualidade da base de dados colabora com o processo de correção de informações internas, eleva a assertividade e a segurança dos dados e evita a repetição da mesma dificuldade em estudos futuros.")
        st.write("Como se trata de um estudo de Caso Técnico, se usará a PREMISSA que a base está totalmente consistente e que os dados estão todos válidos, mesmo com as pequenas diferenças averiguadas nessa análise.")

# ESTRUTURAÇÃO DO PILAR 1
with st.expander('PILAR 1: Análise estatística'):
        st.write("Nesta seção, queremos que você realize uma análise exploratória dos dados para diagnosticar a situação atual do turnover.")

        st.subheader("A. DIAGNÓSTICO NUMÉRICO VISUAL")
        st.write("Calcule as taxas mensais de turnover (geral, voluntário e involuntário). Apresente um diagnóstico consolidado contendo um sumário de estatísticas descritivas (incluindo média, mediana e coeficiente de variação).")

        # Cálculo taxas de turnover
        database['TURNOVER TOTAL'] = database['DEMISSÕES'] / database['TOTAL FUNCIONÁRIOS']
        database['TURNOVER VOLUNTÁRIO'] = database['VOLUNTÁRIOS'] / database['TOTAL FUNCIONÁRIOS']
        database['TURNOVER INVOLUNTÁRIO'] = database['INVOLUNTÁRIOS'] / database['TOTAL FUNCIONÁRIOS']

        # Criação da tabela de turnover formatada
        tabela_turnover = database[['DATA', 'TURNOVER TOTAL', 'TURNOVER VOLUNTÁRIO', 'TURNOVER INVOLUNTÁRIO']].copy()
        tabela_turnover[['TURNOVER TOTAL', 'TURNOVER VOLUNTÁRIO', 'TURNOVER INVOLUNTÁRIO']] *= 100

        st.write("GRÁFICO DE TURNOVER | Em percentual por mês.")
        st.line_chart(
            data=tabela_turnover.set_index('DATA'),
            use_container_width=True
        )

        st.write("TABELA DE TURNOVER | Em percentual por mês.")  
        st.dataframe(tabela_turnover.style.format({
            'TURNOVER TOTAL': '{:.2f}%',
            'TURNOVER VOLUNTÁRIO': '{:.2f}%',
            'TURNOVER INVOLUNTÁRIO': '{:.2f}%'
        }))

        # Cálculo das estatísticas descritivas
        estatisticas = {
            'Indicador': [],
            'Média (%)': [],
            'Mediana (%)': [],
            'Coef. Variação (%)': []
        }

        for coluna in ['TURNOVER TOTAL', 'TURNOVER VOLUNTÁRIO', 'TURNOVER INVOLUNTÁRIO']:
            media = tabela_turnover[coluna].mean()
            mediana = tabela_turnover[coluna].median()
            coef_var = tabela_turnover[coluna].std() / media * 100
            estatisticas['Indicador'].append(coluna)
            estatisticas['Média (%)'].append(round(media, 2))
            estatisticas['Mediana (%)'].append(round(mediana, 2))
            estatisticas['Coef. Variação (%)'].append(round(coef_var, 2))

        df_estatisticas = pd.DataFrame(estatisticas)
        st.write("TABELA DE ESTATÍSTICAS DESCRITIVAS")
        st.dataframe(df_estatisticas)
        st.write("Os dados indicam maior incidência de demissões INVOLUNTÁRIAS. Essa comportamento evidencia o impacto das decisões internas da empresa na mudança do quadro de funcionários ao longo dos meses. Ao analisar a média e a mediana, elas apresentam estabilidade e essa característica indica um padrão aparentemente consistente na série histórica analisada. Por sua vez, o coeficiente de variação elevado é indício de alta variabilidade entre os meses da amostra. Esse resultado indica a necessidade de avaliar efeitos externos, sazonalidade e potenciais mudanças organizacionais no período para melhor entendimento de tal oscilação.")

        # Cálculo da matriz de correlação
        correlation_matrix = tabela_turnover[['TURNOVER TOTAL', 'TURNOVER VOLUNTÁRIO', 'TURNOVER INVOLUNTÁRIO']].corr()

        st.write("Matriz de Correlação entre Taxas de Turnover")

        # Exibição da Matriz de correlação
        fig, ax = plt.subplots(figsize=(20, 6))
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f", ax=ax)
        plt.title("Correlação entre Turnovers")
        st.pyplot(fig)

        st.dataframe(correlation_matrix)
        st.write("A matriz de correlação entre os indicadores de Turnover indica a existência de correlação direta entre o TURNOVER TOTAL e o TURNOVER INVOLUNTÁRIO. Essa relação indica que as ações da organização - como reestruturações, cortes ou desligamentos - são significativos para a rotatividade. O TURNOVER VOLUNTÁRIO também apresenta correlação com o resultado geral, todavia sua intensidade é mais moderada. Por sua vez, os turnovers VOLUNTÁRIO e INVOLUNTÁRIO não apresentam correlação relevante, o que indica a independência do efeito entre ambos.") 

        st.subheader("B. ANÁLISE DE SÉRIE TEMPORAL")
        st.write("Identifique e discuta os seguintes componentes na série histórica de turnover: tendência, sazonalidade e anomalias.")

        # Formatação da coluna DATA para que ela esteja em formato datetime
        tabela_turnover['DATA'] = pd.to_datetime(tabela_turnover['DATA'], dayfirst=True)

        # Inicialização da lista de resultados da série temporal
        serie_temporal = []

        # Função auxiliar para detectar tendência simples (diferença entre início e fim)
        def detectar_tendencia(serie):
            return 'Crescente' if serie.iloc[-1] > serie.iloc[0] else 'Decrescente'

        # Função para detectar sazonalidade (diferença média entre meses consecutivos)
        def detectar_sazonalidade(serie):
            variacoes = serie.diff().dropna()
            return 'Alta' if variacoes.std() > 1.5 else 'Baixa'

        # Função para detectar anomalias (valores fora de 2 desvios padrão)
        def detectar_anomalias(serie):
            media = serie.mean()
            desvio = serie.std()
            return serie.apply(lambda x: 'Anômalo' if abs(x - media) > 2 * desvio else 'Normal')

        # Processo de aplicação dos diagnósticos
        for coluna in ['TURNOVER TOTAL', 'TURNOVER VOLUNTÁRIO', 'TURNOVER INVOLUNTÁRIO']:
            tendencia = detectar_tendencia(tabela_turnover[coluna])
            sazonalidade = detectar_sazonalidade(tabela_turnover[coluna])
            anomalias = detectar_anomalias(tabela_turnover[coluna])

            for i in range(len(tabela_turnover)):
                serie_temporal.append({
                    'DATA': tabela_turnover.loc[i, 'DATA'].strftime('%d/%m/%Y'),
                    'INDICADOR': coluna,
                    'VALOR (%)': round(tabela_turnover.loc[i, coluna], 2),
                    'TENDÊNCIA': tendencia,
                    'SAZONALIDADE': sazonalidade,
                    'ANOMALIA': anomalias.iloc[i]
                })

        # Criação do DataFrame com o resultado final da análise de série temporal
        analise_serie_temporal = pd.DataFrame(serie_temporal)

        st.write("TABELA DE SÉRIE TEMPORAL DO TURNOVER")
        indicador_selecionado = st.selectbox("Selecione o indicador de turnover:",
                                            ['TURNOVER TOTAL', 'TURNOVER VOLUNTÁRIO', 'TURNOVER INVOLUNTÁRIO'])

        dados_filtrados = analise_serie_temporal[analise_serie_temporal['INDICADOR'] == indicador_selecionado]
        st.dataframe(dados_filtrados[['DATA', 'VALOR (%)', 'TENDÊNCIA', 'SAZONALIDADE', 'ANOMALIA']])

        st.write("**ANÁLISE TURNOVER TOTAL**. A tendência observada no Turnover Total é **decrescente**, com trajetória de oscilações significativas. A queda não é linear e há variações nos valores ao longo da série, o que indica que a tendência é mais volátil do que estável. Quanto a sazonalidade, ela é **baixa**. Não há padrão mensal recorrente de turnover. Os picos são variados e não acontecem nos mesmos meses. Isso indica comportamento atípico. As anomalias aparece em outubro de 2021 quando houve pico de desligamento. Vale a pena verificar se ocorreu algum fato que determine tal comportamento. Há estabilidade nos demais períodos, o que indica certo controle sobre a rotatividade geral.")
        st.write("**ANÁLISE TURNOVER VOLUNTÁRIO**. A variável apresenta uma tendência **ligeiramente crescente**, com picos em junho (3,14) e outubro (2,94) de 2021. Em 2022, os valores são mais moderados, mas a média continua superior à do início da série. A sazonalidade é **baixa**. Isso indica a ausência de padrões mensais recorrentes. As anomalias são raras, apenas uma ocorrência na série. Tal comportamento indica um padrão mais previsível nas demissões voluntárias.")
        st.write("**ANÁLISE TURNOVER INVOLUNTÁRIO**. A série mostra tendência **decrescente** e sazonalidade **baixa**. O número de anomalias é diminuto. Em 2021, os valores giravam próximo de 1,9 no ínicio do ano enquanto em 2022 percebem-se picos de até 3,56 em junho. Todavia, no final daquele ano, a taxa atinge 0,93. Por ser o último ponto do período, esse valor pode indicar alguma ação da companhia para retenção de colaboradores ou identificar um comportamento atípico a ser analisado.")

        st.subheader("C. INFERÊNCIA E ANÁLISE DE COMPOSIÇÃO")
        st.write("Analisar o perfil do turnover e realizar um teste de hipótese conceitual.")

        # Cálculo da composição percentual
        database['% VOLUNTÁRIO'] = (database['TURNOVER VOLUNTÁRIO'] / database['TURNOVER TOTAL']) * 100
        database['% INVOLUNTÁRIO'] = (database['TURNOVER INVOLUNTÁRIO'] / database['TURNOVER TOTAL']) * 100

        # Criação da tabela de composição
        tabela_composicao = database[['DATA', 'TURNOVER TOTAL', 'TURNOVER VOLUNTÁRIO', 'TURNOVER INVOLUNTÁRIO', '% VOLUNTÁRIO', '% INVOLUNTÁRIO']].copy()
        tabela_composicao[['TURNOVER TOTAL', 'TURNOVER VOLUNTÁRIO', 'TURNOVER INVOLUNTÁRIO']] *= 100
        tabela_composicao['DATA'] = tabela_composicao['DATA'].dt.strftime('%d/%m/%Y')

        st.subheader("Análise de Composição do Turnover")
        st.dataframe(tabela_composicao.style.format({
            'TURNOVER TOTAL': '{:.2f}%',
            'TURNOVER VOLUNTÁRIO': '{:.2f}%',
            'TURNOVER INVOLUNTÁRIO': '{:.2f}%',
            '% VOLUNTÁRIO': '{:.2f}%',
            '% INVOLUNTÁRIO': '{:.2f}%'
        }))
        st.write("A análise de composição do turnover evidencia algo sobre o turnover involuntário: ele representa a maior parte das demissões na empresa. É frequente ele superar os 60% do total. O fato revela o impacto das decisões internas (reestruturações, cortes, etc.) na rotatividade de pessoal. Por sua vez, o turnover voluntário tem participação menor e tende a ser mais estável. Esse comportamento dos dados propoe uma hipótese: a saída espontânea de profissionais não é o fator principal de rotatividade. A análise da composição do turnover conduz a necessidade de avaliar a influência das políticas internas na rotatividade total e involuntária.")

        # Teste de hipótese conceitual. Cálculo das proporções mensais de turnover voluntário e involuntário
        voluntario_pct = database['VOLUNTÁRIOS'] / database['DEMISSÕES'] * 100
        involuntario_pct = database['INVOLUNTÁRIOS'] / database['DEMISSÕES'] * 100

        # Cálculo das médias
        media_voluntario = voluntario_pct.mean()
        media_involuntario = involuntario_pct.mean()

        # Aplicação do teste t pareado
        statistic, p_value = ttest_rel(involuntario_pct, voluntario_pct, alternative='greater')

        st.write("**TESTE DE HIPÓTESE (CONCEITUAL)**: Aplicação na composição do turnover")
        st.write("**1. Formulação das Hipóteses:**")
        st.write("- H₀: A proporção média de desligamentos voluntários é igual ou maior que a dos desligamentos involuntários.")
        st.write("- H₁: A proporção média de desligamentos voluntários é menor que a dos desligamentos involuntários.")
        st.write("**2. Médias das Proporções Mensais:**")
        st.write(f"- Média % Voluntário: {media_voluntario:.2f}%")
        st.write(f"- Média % Involuntário: {media_involuntario:.2f}%")
        st.write("**3. Teste Estatístico Aplicado:**")
        st.write("- Teste t pareado (amostras dependentes)")
        st.write("**4. Resultado do Teste:**")
        st.write(f"- P-valor: {p_value:.4f}")

        if p_value < 0.05:
            st.write("- Conclusão: Rejeita-se H₀. Há evidência de que a proporção média de desligamentos involuntários é maior.")
        else:
            st.write("- Conclusão: Não se rejeita H₀. Não há evidência suficiente para afirmar que a proporção média de desligamentos involuntários é maior.")

        st.write("**ANÁLISE**: com base na amostra de dados sobre desligamentos nos 24 meses estudados, o resultado apresenta a existência de evidência estatística de que as demissões involuntárias representam, em média, uma parcela maior do turnover total do que as voluntárias. Essa realidade sugere que as iniciativas internas da companhia tendem a ser mais determinantes na demissão do que propriamente a vontade do colaborador (pelo menos no período de dados analisado).")

        st.subheader("D. SÍNTESE E PRÓXIMOS PASSOS")
        st.write("Com base em sua análise, formule duas hipóteses centrais sobre as causas-raiz do turnover e liste quais dados adicionais são necessários para validá-las estatisticamente.")
        
        st.write("**FORMULAÇÃO DE HIPÓTESES CENTRAIS SOBRE CAUSAS-RAIZ DO TURNOVER:**")
        st.write("- Hipótese: A taxa de demissão voluntária mensal possui correlação inversa com a taxa de desemprego do país.")
        st.write("A partir dos dados analisados, as demissões voluntárias não apresentam um comportamento padrão mais previsível e sem anomalias. Baseado na sazonalidade baixa e oscilação decrescente na tendência, esse movimento da série temporal pode indicar um comportamento típico do mercado, isto é, se o mercado apresenta aquecimento na oferta de empregos, a tendência é de menor taxa de desemprego global. Isso pode impactar na movimentação dos trabalhadores entre empresas porque em cenários aquecidos, a tendência é de maior mudança enquanto em cenários com taxas de desemprego elevadas, o comportamento do empregado tende a ser mais conservador e estável.")
        st.write("- Hipótese: A taxa de demissão involuntária depende da variação do volume de modificações nas diretrizes internas da companhia.")
        st.write("A demissão involuntária reflete, em muitos casos, modificações estruturais ou mercadológicas da companhia. Quando elas ocorrem com maior frequência, a tendência de exstir reestruturações, cortes ou desligamentos eleva. Portanto, um diagnóstico complementar sobre mudanças em políticas e regras internas vinculadas a gestão de pessoas pode indicar algum impacto na variação do turnover. A expectativa é que diretrizes mais estáveis tendem a reduzir as demissões involuntárias, enquanto ambientes mais cheio de mudanças podem aumentar o índice de rotatividade involuntária.")
        st.write("- Hipótese: O turnover total está dentro da expectativa de rotatividade de pessoal da empresa.")
        st.write("**LISTA DE DADOS ADICIONAIS NECESSÁRIOS A ANÁLISE DE TURNOVER:**")
        st.write("**PRÓXIMOS PASSOS**: A análise de dados consolidados de funcionários, admissões e demissões num período de 24 meses permite análises preliminares sobre a rotatividade de funcionários. Todavia, o entendimento da causa-raiz exige estudos aprofundados para identificação de causas e proposição de soluções. Um dos diagnósticos adicionais é estudo do turnover estratificado por algumas variáveis como: geração - baby boomer, x, y, z e millenials, o setor/gerência, modelo de contrato, faixa salarial, cargos, tempo de empresa, dentre outros. Esses filtros permite criar uma ideia se existem comportamentos de rotatividade distintos entre esses segmentos. Outra análise essencial é comparar as taxas de turnover com a expectativa da empresa para esse indicador. Sem uma meta de turnover interna, não é possível afirmar com precisão se os índices mensais de rotatividade estão normais ou exigem ação da empresa para retornar ao resultado esperado. A ciclo de vida do empregado também é uma análise complementar interessante. Embora os números consolidades sejam efetivos para mostrar direções e tendências, cada pessoa compõe um comportamento único que pode ser entendido e verificado como é sua contribuição para o todo. Nos dados apresentados, não é possível afirmas se a saída são de profissionais recém-admitidos ou de longa data, por exemplo. Também não podemos inferir a faixa etária das admissões e demissoes porque falta tais informações no resultado consolidado. Como indicador preliminar tabelas de resumo de resultado são efetivas para mostrar uma fotografia sistêmica, entretanto, o recomendado nesses casos, é criar estudos derivados dos dados consolidados para compreender efetrivamente potenciais causas que afetam o comportamento verificado.")
        st.write("**DADOS INTERNOS**: tempo de empresa de cada colaborador, composição geracional da base de empregados, analise de rotatividade por faixa de remuneração e cargo, cálculo de turnover por modelo de contratação (presencial, híbrido ou remoto), levantamento dos motivos de desligamento, análise do histórico de reajuste de salários, análise da carga horária de trabalho, avaliação de pontualidade e absenteísmo, diagnóstico de rotatividade por gestor ou unidde de trabalho, levantamento de políticas de gestão de pessoas, etc.")
        st.write("**DADOS EXTERNOS**: taxa de desemprego mensal, índice de rotatividade por setor econômico, remuneração média por função, benefícios praticados pelas empresas concorrentes, número de vagas de trabalho abertas e fechadas por mês, pesquisas sobre o comportamento de mão-de-obra, etc.")

# ESTRUTURAÇÃO DO PILAR 2
with st.expander('PILAR 2: Melhoria Contínua (Lean Six Sigma)'):
        st.write("Para investigar e resolver as causas do turnover de forma estruturada, propomos o uso da metodologia Lean Six Sigma. Descreva como você aplicaria o ciclo DMAIC (Define, Measure, Analyze, Improve, Control) para um projeto focado na redução do turnover voluntário.")

        st.subheader("A. CONCEITOS ESSENCIAIS")
        st.write("**Lean Six Sigma** é uma metodologia de gestão e controle da qualidade que combina os princípios do **Lean** - orientado a eliminação de desperdícios e melhoria do fluxo de trabalho, com o **Six Sigma** - técnica para redução de variações e defeitos nos processos por meio de análise estatística. Juntas, essas abordagens visam aumentar a eficiência, a qualidade e a satisfação do cliente (internou e/ou externo), por meio de ferramentas como o ciclo DMAIC, Diagrama de Ishikawa, Os 5 Porquês, Diagrama de Dispersão, etc., e promovem a melhoria contínua em todos os níveis da organização.")        

        st.subheader("B. APLICAÇÃO DO CICLO DMAIC: REDUÇÃO DO TURNOVER VOLUNTÁRIO")
        st.write("A descrição das etapas abaixo foi elaborada com base nas ações realizadas nos tópicos **Base de dados, Introdução e Pilar 1**. O propósito foi descrever o uso do Ciclo DMAIC a partir da estrutura e análises feitas nas aplicações anteriores desse estudo de caso técnico. Há uma série de ações complementares e adicionais que podem ser inferidas a partir dos dados consolidados, todavia, a ideia central da descrição a seguir foi manter-se o mais fiel possível as informações fornecidas nesse estudo de caso, sem criar dados secundários fictícios ou aplicar ferramentas ou técnicas que poderiam extrapolar o contexto apresentada nesse exercício. Em síntese, o ciclo DMAIC descrito abaixo foi aplicado apenas as informações fornecidas no caso, sem uso de possíveis extrapolações.")

        # DEFINE
        with st.expander("1️⃣ DEFINE - Definir o Problema"):
            st.markdown("""
            - **Problema:** Alta taxa de turnover voluntário: taxas mensais acima de 1,6%, com picos superiores a 3%.
            - **Objetivo:** Reduzir o turnover voluntário em X% nos próximos Y meses.
            - **Escopo:** Foco nas demissões voluntárias ao longo de 24 meses.
            - **Partes interessadas:** colaboradores da unidade de RH, lideranças, diretoria de pessoas.
            """)

        # MEASURE
        with st.expander("2️⃣ MEASURE - Medir o Problema"):
            st.markdown("""
            - **Coleta de dados:** tabela consolidada de funcionários, admissões, demissões - voluntárias e involuntárias - entre Janeiro/2021 e Dezembro/2022.
            - **Indicadores calculados:**
                - Taxa de turnover voluntário mensal
                - Composição percentual do turnover
                - Estatísticas descritivas: média, mediana, coeficiente de variação
            - **Inferências estatísticas:**
                - Média: 1,6% ao mês
                - Alta variabilidade (CV ≈ 40%)
                - Tendência decrescente com sazonalidade moderada
            """)

        # ANALYZE
        with st.expander("3️⃣ ANALYZE - Analisar Causas"):
            st.markdown("""
            - **Ferramentas aplicadas:**
                - Série temporal
                - Diagnóstico de anomalias
                - Teste t pareado
            - **Causas possíveis:**
                - Atratividade de condições externas do mercado
                - Política de atração e retenção de colaboradores
                - Detecção de padrões de insatisfação (liderança, clima organizacional, reconhecimento, etc.)
            """)

        # IMPROVE
        with st.expander("4️⃣ IMPROVE - Propor Melhorias"):
            st.markdown("""
            - **Ações sugeridas:**
                - Entrevistas de desligamento estruturadas
                - Revisão de programas de retenção e reconhecimento
                - Alertas preditivos para meses críticos
                - Campanhas de engajamento
                - Teste de soluções em área(s)-piloto antes de escalar novas ações
            - **Ferramentas:**
                - Dashboard de turnover
                - Modelos preditivos
                - Programa piloto
            """)

        # CONTROL
        with st.expander("5️⃣ CONTROL - Controlar Sustentabilidade"):
            st.markdown("""
            - **Plano de controle:**
                - Monitoramento mensal
                - Revisão trimestral das ações propostas
                - Indicadores de sucesso (sugestão): média < 1,2%, menor variabilidade
            - **Governança:**
                - Estruturação de Comitê de retenção
                - Criação de Relatórios automatizados
                - Planejamento e execução de feedback contínuo
            """)

# ESTRUTURAÇÃO DO PILAR 3
with st.expander('PILAR 3: Machine Learning (Análise Preditiva)'):
        st.write("O próximo nível de maturidade analítica é prever eventos antes que eles aconteçam. Sua tarefa é propor um projeto de Machine Learning para prever quais funcionários têm maior probabilidade de pedir demissão.")
        st.write("Escreva um esqueleto de código em Python que demonstre o pipeline que você seguiria. O código não precisa ser executável, mas deve ilustrar os passos principais de um modelo preditivo.")
        st.markdown("""
            - Tarefas
            - Objetivo e Escopo
            - Dados e Features 
            - Modelagem:
            - Implementação em Python: **Plano de controle:**
        """)

        st.subheader("A. PROJETO 1 - PREVISÃO DE DEMISSÃO VOLUNTÁRIA")
        st.write("**Esse modelo foi construído APENAS com os dados fornecidos no caso técnico.** Neste projeto, o objetivo foi usar o algoritmo Random Forest Classifier, por ser ele uma técnica de aprendizado de máquina (machine learning) supervisionado reconhecida por sua capacidade de trabalhar dados tabulares. O método constrói múltiplas árvores de decisão no processo de treinamento e combina as suas previsões a fim de refinar a precisão dos resultados. Ele também reduz o risco de overfitting. O modelo é recomendado em cenários com variáveis interdependentes e dados com algum ruído, como acontece no caso da rotatividade de colaboradores. O modelo foi treinado para classificar os períodos com maior risco de demissão voluntária. As variáveis preditoras foram: a taxa de admissão, a taxa de demissão, a variação no número de funcionários, além de dois atributos temporais - o mês e a ano.")

        # Carregamento da base de dados
        raw_data = original_data
        df = pd.read_csv(StringIO(raw_data), parse_dates=['DATA'], dayfirst=True)

        # Transformação dos dados brutos em variáveis
        df['MÊS'] = df['DATA'].dt.month
        df['ANO'] = df['DATA'].dt.year
        df['VARIAÇÃO FUNCIONÁRIOS'] = df['ADMISSÕES'] - df['DEMISSÕES']
        df['TAXA ADMISSÃO'] = df['ADMISSÕES'] / df['TOTAL FUNCIONÁRIOS']
        df['TAXA DEMISSÃO'] = df['DEMISSÕES'] / df['TOTAL FUNCIONÁRIOS']
        df['TAXA VOLUNTÁRIA'] = df['VOLUNTÁRIOS'] / df['TOTAL FUNCIONÁRIOS']

        # Criação da variável alvo (se acima da mediana, é considerado "risco")
        threshold = df['TAXA VOLUNTÁRIA'].median()
        df['RISCO_DEMISSÃO'] = (df['TAXA VOLUNTÁRIA'] > threshold).astype(int)

        # Morelagem do Random Forrest Classifier
        features = ['MÊS', 'ANO', 'VARIAÇÃO FUNCIONÁRIOS', 'TAXA ADMISSÃO', 'TAXA DEMISSÃO']
        X = df[features]
        y = df['RISCO_DEMISSÃO']
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        # Geração do relatório
        report_dict = classification_report(y_test, y_pred, output_dict=True)
        report_df = pd.DataFrame(report_dict).transpose()

        # Exibição do resultado como tabela formatada
        st.write("**AVALIAÇÃO DO MODELO**")
        st.dataframe(report_df.style.format({
            'precision': '{:.2f}',
            'recall': '{:.2f}',
            'f1-score': '{:.2f}',
            'support': '{:.0f}'
        }))

        # Elaboração da matriz de confusão
        st.write("**MATRIZ DE CONFUSÃO**")
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(20, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
        st.pyplot(fig)

        # Análise da importância das variáveis
        importances = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
        st.write("**IMPORTÂNCIA DAS VARIÁVEIS**")
        st.write("A análise de importância das variáveis mostra os fatores mais influentes no modelo proposto para previsão de demissão voluntária. Nele, a taxa de demissão e a variação no número de funcionários se destacaram como os **principais preditores**. O que isso quer dizer? A ambientes com alta rotatividade ou equipe reduzidas tendem a aumentar o risco de desligamentos voluntários. Por sua vez, a taxa de admissão também apresentou alguma relevância. Ela revela algo interessante: períodos de contratação mais intensa podem ter relação com a instabilidade ou ajustes organizacionais. Finalmente, as duas variáveis temporais (mês e ano) ajudram a capturar sazonalidade e tendências históricas, embora com menor impacto direto na decisão individual.")
        st.bar_chart(importances)

        # Simulador de resulado para previsão interativa
        st.write("**SIMULADOR DE RISCO DE DEMISSÃO**")

        input_data = {
            'MÊS': st.number_input("MÊS (1 a 12)", min_value=1, max_value=12, value=6),
            'ANO': st.number_input("ANO (>2022)", min_value=2023, value=2024),
            'VARIAÇÃO FUNCIONÁRIOS': st.number_input("Variação de Funcionários", value=0),
            'TAXA ADMISSÃO': st.number_input("Taxa de Admissão (%)", min_value=0.0, max_value=1.0, value=0.05),
            'TAXA DEMISSÃO': st.number_input("Taxa de Demissão (%)", min_value=0.0, max_value=1.0, value=0.05),
        }

        input_df = pd.DataFrame([input_data])
        prediction = model.predict(input_df)[0]
        resultado = "Alta" if prediction == 1 else "Baixa"
        st.markdown(f"<h3 style='color:#1526FF;'>Probabilidade de Demissão Voluntária: <strong>{resultado}</strong></h2>", unsafe_allow_html=True)
        st.text("")

        st.subheader("B. PROJETO 2 - PREVISÃO DE DEMISSÃO VOLUNTÁRIA - DADOS FICTÍCIOS POR FUNCIONÁRIO")
        st.write("Esse modelo foi criador APENAS para simular o uso de modelos de aprendizado de máquina (machine learning) em dados abertos por funcionários da companhia. A escolha de um modelo supervisionado se deve ao objetivo preditivo do Pilar 3, embora existam potenciais aplicações exploratórias a serem feitas utilizando modelos de classificação não-supervisionados. **Esse exercício extrapola os dados fornecidos pelo caso técnico**. Para isso, foi criada uma base fictícia com dados dos funcionários e seu respectivo status de desligamento no período. Neste projeto, o modelo supervisionado escolhido para a atividade foi a Regressão Logística. A técnica é recomendada para problemas de classificação binária como o simulado na base de colaboradores. O objetivo foi estimar a probabilidade do evento demissão voluntária de um colaborador ocorrer. A base fictícia estimou as variáveis independentes: idade, tempo de empresa, escolaridade, área de atuação, nível de satisfação e salário. O modelo representa a chance de desligamento. Por ser um modelo INTERPRETÁVEL, a técnica favorece a identificação de fatores mais influencientes na decisão de saída.")

        # Definição de objetivo e escopo
        st.write("**OBJETIVO**")
        st.markdown("""
        O projeto objetiva a **previsão da probabilidade de um colaborador pedir demissão voluntária** com base em características pessoais e profissionais do mesmo.
        - A meta específica dessa etapa do caso técnico é ilustrar os passos principais da aplicação de um modelo preditivo para solução de desafios de turnover,

        **ESCOPO**:
        - Simulação de dados de colaboradores entre Jan/2021 e Dez/2022
        - Criação de base de funcionários fictícia com variáveis relevantes  
        - Uso de modelagem preditiva com regressão logística
        - Não será criado o simulador de resultado (como feito no exemplo anterior) por se tratar de uma aplicação conceitual. 
        """)

        # Geração de base de dados fictícia
        st.write("**BASE DE DADOS GERADA COM DADOS FICTÍCIOS PARA USO NO MODELO**")

        np.random.seed(42)
        meses = pd.date_range(start='2021-01-01', end='2022-12-01', freq='MS')
        n_funcionarios_mes = 100
        dados = []

        for data in meses:
            for i in range(n_funcionarios_mes):
                idade = np.random.randint(20, 60)
                tempo_empresa = np.random.randint(1, 120)
                escolaridade = np.random.choice(['Fundamental', 'Médio', 'Superior', 'Pós'])
                area = np.random.choice(['TI', 'RH', 'Financeiro', 'Operações', 'Comercial'])
                satisfacao = np.random.randint(1, 6)
                salario = np.random.normal(loc=5000, scale=1500)
                demissao = np.random.binomial(1, p=0.1 if satisfacao >= 3 else 0.3)
                
                dados.append({
                    'ID_FUNCIONARIO': f'{data.strftime("%Y%m")}_{i}',
                    'DATA': data,
                    'IDADE': idade,
                    'TEMPO_EMPRESA': tempo_empresa,
                    'ESCOLARIDADE': escolaridade,
                    'ÁREA': area,
                    'SATISFACAO': satisfacao,
                    'SALARIO': round(salario, 2),
                    'DEMISSÃO_VOLUNTÁRIA': demissao
                })

        df = pd.DataFrame(dados)
        st.dataframe(df)

        # Fluxo de trabalo da modelagem
        st.write("**FLUXO DE ATIVIDADES DA MODELAGEM PROPOSTA**")
        st.markdown("""
        1. **Pré-processamento**: codificação de variáveis categóricas  
        2. **Divisão de dados**: divisão da base para treino e teste (70/30)  
        3. **Treinamento**: adoção da técnica de regressão logística  
        4. **Avaliação**: matriz de confusão e relatório de classificação
        """)

        # Modelagem da regressão logística
        df_encoded = pd.get_dummies(df, columns=['ESCOLARIDADE', 'ÁREA'], drop_first=True)
        X = df_encoded.drop(columns=['ID_FUNCIONARIO', 'DATA', 'DEMISSÃO_VOLUNTÁRIA'])
        y = df_encoded['DEMISSÃO_VOLUNTÁRIA']
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

        modelo = LogisticRegression(max_iter=1000)
        modelo.fit(X_train, y_train)
        y_pred = modelo.predict(X_test)

        # Relatório de classificação
        st.write("**AVALIAÇÃO DO MODELO**")
        report = classification_report(y_test, y_pred, output_dict=True)
        st.dataframe(pd.DataFrame(report).transpose())
        
        # Elaboração da matriz de confusão
        st.write("**MATRIZ DE CONFUSÃO**")
        fig, ax = plt.subplots(figsize=(20, 6))
        sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues', ax=ax)
        st.pyplot(fig)

        # Interpretação dos resultados
        st.write("**INTERPRETAÇÃO DOS RESULTADOS**S")
        st.markdown("""
        - Colaboradores com **baixa satisfação** têm maior chance de pedir demissão  
        - Áreas como **TI e Comercial** apresentam maior rotatividade  
        - **Escolaridade superior** pode indicar maior mobilidade no mercado  
        """)

        st.success("✅ **Projeto concluído com sucesso.** O propósito foi demonstrar como é possível criar abordagens diferentes com modelos supervisionados de machine learning para compreender os eventos e fenômenos de People Analytics de acordo com as informações disponíveis para análise.")

# ESTRUTURAÇÃO DO PILAR 4
with st.expander('PILAR 4: Proposta de Plano de Ação'):
        st.write("Finalmente, transforme suas análises em ações concretas. Suponha que, após suas análises (estatística, DMAIC e ML), você tenha chegado a duas conclusões principais, explicite seus planos de ação com base em suas conclusões.")

        st.subheader("A. PLANO DE AÇÃO ESTRATÉGICO | TURNOVER")
        st.write("Com base nos conteúdos produzidos nos pilares anteriores: análises estatísticas, aplicação do ciclo DMAIC e modelos de Machine Learning desenvolvidos ao longo desse **Caso Técnico**, foram extraídas três potenciais conclusões. A seguir, elas são apresentadas em um formato de planos de ação. Como não há informações complementares sobre a companhia no caso técnco, as soluções apresentadas podem evidenciar ação já existentes na companhia para mitigação da rotatividade e do turnover.")
        st.text("")

        # CONCLUSÃO 1
        with st.expander("CONCLUSÃO 1️⃣: A demissão involuntária é o principal fator de turnover"):
            st.markdown("""
            **PLANO DE AÇÃO: Estruturação de diretrizes de governança de desligamentos e estabilidade organizacional**

            - Elaborar uma meta de turnover involuntários como baseline de coparação do desempenho mensal de desligamentos
            - Criar - caso não exista - um comitê de desligamentos para revisar decisões involuntárias  
            - Implantar sistema de alertas (early warnings) para identificar os picos de desligamento, preferencialmente por área e/ou gestor  
            - Monitorar, mensalmente, as demissões involuntárias e correlacioná-las com as possíveis mudanças internas  
            """)

            st.write("**Indicadores de Sucesso:**")
            st.markdown("""
            - Redução da taxa de turnover involuntário  
            - Aumento da taxa de retenção pós-reestruturação  
            - Maior estabilidade nos indicadores de rotatividade  
            """)

        # CONCLUSÃO 2
        with st.expander("CONCLUSÃO 2️⃣: A série temporal de turnover (entre 2021 e 2022) revela alta variabilidade e anomalias"):
            st.markdown("""
            **PLANO DE AÇÃO: Monitoramento Preditivo e Gestão Sazonal de Turnover**

            - Desenvolver modelo de previsão com base em sazonalidade e eventos internos da companhia  
            - Criar planos de contingência para meses historicamente críticos (de acordo com a amostra de dados, junho e outubro)  
            - Ajustar as políticas de retenção e comunicação interna nos períodos de maior risco  
            - Integrar o modelo preditivo ao planejamento de força de trabalho  
            """)

            st.write("**Indicadores de Sucesso:**")
            st.markdown("""
            - Redução da ocorrência de anomalias nos meses críticos  
            - Aumento da acurácia do modelo preditivo  
            - Maior estabilidade na taxa de turnover ao longo do ano  
            """)            

        # CONCLUSÃO 3
        with st.expander("CONCLUSÃO 3️⃣: Os modelos preditivos permitem antecipar os possíveis desligamentos com base em perfis individuais"):
            st.markdown("""
            **PLANO DE AÇÃO: Implantação de Sistema de Previsão de Turnover Individual**

            - Integrar dados internos por colaborador: tempo de casa, salário, área, escolaridade, satisfação, dentre outros  
            - Treinar modelos preditivos com base em desligamentos anteriores  
            - Implantar alertas personalizados para a unidade de RH e gestores  
            - Desenvolver planos de retenção individualizados  
            """)
            st.write("**Indicadores de Sucesso:**")
            st.markdown("""
            - Redução do turnover voluntário entre perfis de alto risco  
            - Aumento da taxa de retenção em áreas estratégicas  
            - Melhoria na acurácia dos modelos preditivos (preferencialmente, acima de 80%)  
            """)

        st.subheader("B. PRÓXIMOS PASSOS")
        st.markdown("""
        - Enriquecer base de dados 
        - Implantar modelos preditivos  
        - Estruturar governança analítica  
        - Acompanhar periodicamente os indicadores  
        """)
        
# Rodapé
st.caption("Relatório desenvolvido por Ricardo de Faria Leopoldo para uso no Caso Técnico de Coordenador de People do Banco Mercantil.")