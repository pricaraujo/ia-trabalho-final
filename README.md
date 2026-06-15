# Classificação de Fitopatologias em Folhas: Uma Abordagem Baseada em Visão Computacional e Aprendizado Supervisionado por Priscila Araújo
1. **Cromatismo (Espaço HSV):** Extração de um Histograma 3D ($8 \\times 8 \\times 8 = 512$ bins) focando na componente de matiz (*Hue*) para capturar cloroses (amarelamentos) e necroses foliares de forma imune a variações de iluminação.
2. **Textura Espacial (Laplaciano):** Cálculo da Variância do Laplaciano (1 feature) para atuar como detector de altas frequências espaciais, identificando a rugosidade gerada por colônias de fungos e esporulações.
3. **Early Fusion:** Concatenação em um vetor denso e altamente informativo de **513 dimensões**, padronizado via Z-score (`StandardScaler`).

## 📊 Metodologia de Validação e Resultados

Para garantir a reprodutibilidade e neutralizar o desbalanceamento severo entre classes do dataset, aplicou-se a estratégia de **Validação Cruzada Estratificada em 5 Dobras (Stratified 5-Fold Cross-Validation)**. O escalonamento de recursos foi isolado estritamente dentro das dobras de treino para blindar o modelo contra vazamento de dados (*data leakage*).

Abaixo está o desempenho consolidado dos experimentos (média das 5 dobras):

| Modelo Avaliado | Acurácia Média (CV) | F1-Score Macro (CV) | Estabilidade (Desvio Padrão) | Papel no Experimento |
| :--- | :---: | :---: | :---: | :--- |
| **Regressão Logística** | 91.36% | 90.33% | $\pm$ 0.0064 | **Baseline**: Medir o poder linear das features isoladas. |
| **Random Forest** | 96.08% | 95.09% | $\pm$ 0.0033 | **Robustez**: Testar ganho não-linear via *Bagging* paralelo. |
| **XGBoost (SOTA)** | **97.10%** | **96.23%** | **$\pm$ 0.0025** | **Performance**: Teto de acurácia via *Boosting* sequencial. |

## 🛠️ Industrialização & Evolução (Roadmap)

* **Pipeline de MLOps Nativo:** Modularização do extrator OpenCV em containers Docker leves para ingestão assíncrona, consumindo apenas o vetor numérico no servidor de inferência final exposto via **FastAPI**.
* **Abordagem Topológica (GNN):** Transição do espaço Euclidiano rígido para representações em Grafos $G=(V,E)$. Mapeamento de superpixels como nós e nervuras foliares como arestas através de Redes Convolucionais em Grafos (**GCN**), simulando a dispersão biológica real das patologias.
"""


