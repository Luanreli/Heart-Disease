import ucimlrepo
from ucimlrepo import fetch_ucirepo
import pandas as pd
import scipy.stats as stats
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Carregar o conjunto de dados sobre doenças cardíacas da UCI Repository
heart_disease = fetch_ucirepo(id=45)
X = heart_disease.data.features
y = heart_disease.data.targets
df = pd.concat([X, y], axis=1)

# Distribuição da Variável Alvo
target_distribution = df['num'].value_counts(normalize=True)
print("Distribuição da variável alvo 'num':")
print(target_distribution)
print("_" * 30)

# Caracterização Estatística dos Atributos
print("Caracterização Estatística dos Atributos:")
print("_" * 30)

for column in df.columns:
    print(f"Atributo: {column}")

    if pd.api.types.is_numeric_dtype(df[column]):
        print(f"  Média: {df[column].mean():.2f}")
        print(f"  Mediana: {df[column].median():.2f}")
        print(f"  Desvio Padrão: {df[column].std():.2f}")
        print(f"  Q1: {df[column].quantile(0.25):.2f}")
        print(f"  Q3: {df[column].quantile(0.75):.2f}")
        print(f"  Obliquidade: {stats.skew(df[column]):.2f}")
        print(f"  Curtose: {stats.kurtosis(df[column]):.2f}")
    else:
        print("  Frequência:")
        print(df[column].value_counts())
        print(f"  Moda: {df[column].mode()[0]}")

    print("_" * 30)

# Verificação de Valores Inválidos
print("Verificação de Valores Inválidos:")
print("_" * 30)

for column in ['age', 'trestbps', 'chol', 'thalach', 'oldpeak', 'ca']:
    invalid_values = df[(df[column] < 0) | (df[column] == np.inf)][column]
    if not invalid_values.empty:
        print(f"Valores inválidos em {column}:")
        print(invalid_values)
        print("_" * 30)

# Valores Ausentes
missing_values = df.isnull().sum()
print("Valores Ausentes por Coluna:\n", missing_values)
print("_" * 30)

# Tipos de Dados
data_types = df.dtypes
print("\nTipos de Dados por Coluna:\n", data_types)
print("_" * 30)

# Idades Inválidas
invalid_ages = df[df['age'] < 0]
print("\nIdades Inválidas:\n", invalid_ages)
print("_" * 30)

# Linhas Duplicadas
duplicate_rows = df[df.duplicated()]
print("\nLinhas Duplicadas:\n", duplicate_rows)
print("_" * 30)

# Atributos Altamente Correlacionados
correlation_matrix = df.corr()
highly_correlated = correlation_matrix[correlation_matrix > 0.8]
print("\nAtributos Altamente Correlacionados:\n", highly_correlated)
print("_" * 30)

# Detecção de Outliers usando IQR
def detect_outliers_iqr(data, column):
    Q1 = data[column].quantile(0.25)
    Q3 = data[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outliers = data[(data[column] < lower_bound) | (data[column] > upper_bound)]
    return outliers

for column in df.select_dtypes(include=np.number).columns:
    outliers = detect_outliers_iqr(df, column)
    if not outliers.empty:
        print(f"Outliers em {column}:")
        print(outliers[column])
        print("_" * 35)

# Matriz de Correlação
correlation_matrix = df.corr().round(2)
print("Matriz de Correlação:")
print(correlation_matrix)
print("_" * 35)

# Identifica pares de atributos com correlação acima de 0.8
highly_correlated = []
for i in range(len(correlation_matrix.columns)):
    for j in range(i + 1, len(correlation_matrix.columns)):
        if abs(correlation_matrix.iloc[i, j]) > 0.8:
            col1 = correlation_matrix.columns[i]
            col2 = correlation_matrix.columns[j]
            highly_correlated.append((col1, col2))

if highly_correlated:
    print("Atributos Altamente Correlacionados:")
    print(highly_correlated)
else:
    print("Nenhum atributo altamente correlacionado encontrado (limiar > 0.8).")
print("_" * 35)

# Matriz de Covariância
covariance_matrix = df.cov().round(2)
print("Matriz de Covariância:")
print(covariance_matrix)
print("_" * 35)

# Seleciona os atributos quantitativos
quantitative_attributes = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak', 'ca']
covariance_matrix = df[quantitative_attributes].cov().round(2)
correlation_matrix = df[quantitative_attributes].corr().round(2)

print("Matriz de Covariância:")
print(covariance_matrix)
print("\nMatriz de Correlação:")
print(correlation_matrix)

# Visualização dos Atributos Preditivos com Boxplots
predictive_attributes = df.columns[:-1]
plt.figure(figsize=(12, 8))
for i, column in enumerate(predictive_attributes):
    plt.subplot(4, 4, i + 1)
    sns.boxplot(y=df[column])
    plt.title(column)

plt.tight_layout()
plt.show()

# Aplicação da Função para Identificar e Exibir Outliers
for column in predictive_attributes:
    outliers = detect_outliers_iqr(df, column)
    if not outliers.empty:
        print(f"Outliers em {column}:")
        print(outliers[column])
        print("-" * 15)

# Histogramas por Classe
class_0 = df[df['num'] == 0]
class_1 = df[df['num'] > 0]

for column in df.columns[:-1]:
    plt.figure(figsize=(5, 4))
    plt.hist(class_0[column].dropna().astype(int), bins=10, alpha=1, label='Classe 0')
    plt.hist(class_1[column].dropna().astype(int), bins=10, alpha=1, label='Classe 1')
    plt.title(column)
    plt.legend()
    plt.show()

# Pré-processamento para Modelagem
categorical_features = ['cp', 'restecg', 'thal', 'slope']
df = pd.get_dummies(df, columns=categorical_features, drop_first=True)

numerical_features = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
scaler = StandardScaler()
df[numerical_features] = scaler.fit_transform(df[numerical_features])

print(df.head())

# PCA para Redução de Dimensionalidade
print("Valores NaN antes do tratamento:")
print(df.isnull().sum())
df.fillna(0, inplace=True)
print("\nValores NaN após o tratamento:")
print(df.isnull().sum())

print("\nValores inf antes do tratamento:")
print(np.isinf(df).sum())
df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.fillna(0, inplace=True)
print("\nValores inf após o tratamento:")
print(np.isinf(df).sum())

pca_test = PCA()
pca_test.fit(df)
explained_variance_ratio = pca_test.explained_variance_ratio_
n_components = np.argmax(np.cumsum(explained_variance_ratio) >= 0.95) + 1
print(f"\nNúmero de componentes para explicar 95% da variância: {n_components}")

pca = PCA(n_components=n_components)
principalComponents = pca.fit_transform(df)
principalDf = pd.DataFrame(data=principalComponents,
                           columns=[f'componente principal {i}' for i in range(1, n_components + 1)])

finalDf = pd.concat([principalDf, df[['num']]], axis=1)

# Visualização em 2D
fig = plt.figure(figsize=(5, 5))
ax = fig.add_subplot(1, 1, 1)
ax.set_xlabel('Componente Principal 1', fontsize=8)
ax.set_ylabel('Componente Principal 2', fontsize=8)
ax.set_title('PCA de 2 Componentes', fontsize=12)

targets = [0, 1, 2, 3, 4]
colors = ['r', 'g', 'b', 'c', 'm']

for target, color in zip(targets, colors):
    indicesToKeep = finalDf['num'] == target
    ax.scatter(finalDf.loc[indicesToKeep, 'componente principal 1'],
               finalDf.loc[indicesToKeep, 'componente principal 2'],
               c=color, s=50)

ax.legend(targets)
ax.grid()
plt.show()