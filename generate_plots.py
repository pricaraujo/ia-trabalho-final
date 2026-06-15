import matplotlib.pyplot as plt
import numpy as np

# Dados extraídos do resultado do seu terminal
modelos = [
    'Regressão Logística\n(Baseline)', 
    'Random Forest\n(Ensemble)', 
    'XGBoost\n(Gradient Boosting)'
]

acuracias = [0.9136, 0.9608, 0.9710]
f1_scores = [0.9033, 0.9509, 0.9623]

# Configuração do estilo e dimensões do gráfico
x = np.arange(len(modelos))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 6), dpi=300)

# Criação das barras
rects1 = ax.bar(x - width/2, acuracias, width, label='Acurácia Média', color='#2b5c8f')
rects2 = ax.bar(x + width/2, f1_scores, width, label='F1-Score Média', color='#469a5a')

# Customização dos eixos e títulos (padrão científico/acadêmico)
ax.set_ylabel('Performance (0.0 a 1.0)', fontsize=12, fontweight='bold', labelpad=10)
ax.set_title('Comparação de Desempenho dos Modelos (Validação Cruzada 5-Fold)', fontsize=14, fontweight='bold', pad=20)
ax.set_xticks(x)
ax.set_xticklabels(modelos, fontsize=11)
ax.set_ylim(0.8, 1.02) # Foco no topo para destacar as diferenças
ax.legend(loc='lower right', fontsize=11)
ax.grid(axis='y', linestyle='--', alpha=0.5)

# Função para colocar os valores textuais em cima das barras
def autolabel(rects):
    for rect in rects:
        height = rect.get_height()
        ax.annotate(f'{height:.2%}',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),  # 3 points vertical offset
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=10, fontweight='bold')

autolabel(rects1)
autolabel(rects2)

plt.tight_layout()

# Salva a imagem direto na sua pasta para colar nos slides
output_path = 'comparativo_modelos_plantvillage.png'
plt.savefig(output_path, bbox_inches='tight')
print(f"[SUCESSO] Gráfico gerado e salvo como: {output_path}")
plt.show()
