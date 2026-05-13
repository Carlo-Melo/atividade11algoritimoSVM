"""
Pipeline Completa de Classificação com SVM (Support Vector Machine)
Análise do Dataset Avocado com 150 instâncias e 3 classes: bacon, fuerte, hass
Atividade 11
Autor: Cientista de Dados
Data: 2026
"""

# ============================================================================
# IMPORTAÇÕES
# ============================================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report, confusion_matrix,
                             ConfusionMatrixDisplay)
from sklearn.inspection import DecisionBoundaryDisplay

# Configurar estilo dos gráficos e suprimir warnings
warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


# ============================================================================
# ETAPA 1: CARREGAMENTO E ANÁLISE EXPLORATÓRIA
# ============================================================================

def carregar_e_explorar_dados(caminho_csv):
    """
    Carrega o arquivo CSV e realiza análise exploratória inicial.

    Args:
        caminho_csv (str): Caminho para o arquivo CSV

    Returns:
        pd.DataFrame: DataFrame com os dados carregados
    """
    print("\n" + "="*70)
    print("ETAPA 1: CARREGAMENTO E ANÁLISE EXPLORATÓRIA")
    print("="*70)

    df = pd.read_csv(caminho_csv)

    print("\n📊 INFORMAÇÕES BÁSICAS DO DATASET:")
    print(f"Shape: {df.shape}")
    print(f"\nTipos de dados:\n{df.dtypes}")

    print("\n📋 Primeiras 5 linhas:")
    print(df.head(5))

    print("\n🔍 Valores nulos:")
    print(df.isnull().sum())

    print(f"\n🔄 Número de duplicatas: {df.duplicated().sum()}")

    print("\n📈 Estatísticas descritivas:")
    print(df.describe())

    print("\n📊 Distribuição das classes:")
    print(df['classe'].value_counts())

    return df


def plotar_distribuicoes(df):
    """
    Plota a distribuição de cada atributo por classe usando violinplot.
    """
    print("\n📊 Gerando gráficos de distribuição por classe...")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Distribuição dos Atributos por Classe — SVM', fontsize=16, fontweight='bold')

    atributos = ['peso', 'diâmetro', 'espessura_casca', 'teor_gordura']
    axes = axes.flatten()

    for idx, atributo in enumerate(atributos):
        sns.violinplot(data=df, x='classe', y=atributo, ax=axes[idx], palette='Set2')
        axes[idx].set_title(f'Distribuição de {atributo}', fontweight='bold')
        axes[idx].set_xlabel('Classe')
        axes[idx].set_ylabel(atributo)

    plt.tight_layout()
    plt.savefig('svm_distribuicoes_por_classe.png', dpi=300, bbox_inches='tight')
    print("✅ Gráfico salvo como 'svm_distribuicoes_por_classe.png'")
    plt.show()


# ============================================================================
# ETAPA 2: PRÉ-PROCESSAMENTO (com normalização — essencial para SVM)
# ============================================================================

def preprocessar_dados(df, random_state=42):
    """
    Realiza o pré-processamento dos dados.
    IMPORTANTE: O SVM é sensível à escala dos dados — normalizamos com StandardScaler.

    Args:
        df (pd.DataFrame): DataFrame com os dados
        random_state (int): Seed para reprodutibilidade

    Returns:
        tuple: X_treino, X_teste, y_treino, y_teste, label_encoder, scaler
    """
    print("\n" + "="*70)
    print("ETAPA 2: PRÉ-PROCESSAMENTO (com normalização para SVM)")
    print("="*70)

    # Separar features e target
    X = df[['peso', 'diâmetro', 'espessura_casca', 'teor_gordura']]
    y = df['classe']

    print(f"\n✅ Features (X) shape: {X.shape}")
    print(f"✅ Target (y) shape: {y.shape}")

    # Codificar classes
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    print(f"\n🔤 Mapeamento das classes:")
    for idx, classe in enumerate(le.classes_):
        print(f"   {classe} → {idx}")

    # Divisão treino/teste 70/30 com stratify
    X_treino, X_teste, y_treino, y_teste = train_test_split(
        X, y_encoded, test_size=0.30, random_state=random_state, stratify=y_encoded
    )

    # ⚠️ Normalização — CRÍTICA para o SVM funcionar bem
    scaler = StandardScaler()
    X_treino_scaled = scaler.fit_transform(X_treino)   # fit apenas no treino
    X_teste_scaled  = scaler.transform(X_teste)        # transform no teste

    print(f"\n📊 Divisão treino/teste:")
    print(f"   Treino: {X_treino.shape[0]} amostras (70%)")
    print(f"   Teste:  {X_teste.shape[0]} amostras (30%)")
    print(f"\n⚙️  Normalização aplicada com StandardScaler.")
    print(f"   Média (treino): {scaler.mean_.round(4)}")
    print(f"   Desvio (treino): {scaler.scale_.round(4)}")

    return X_treino_scaled, X_teste_scaled, y_treino, y_teste, le, scaler, X_treino, X_teste


# ============================================================================
# ETAPA 3: TREINAMENTO DO SVM
# ============================================================================

def treinar_svm(X_treino, y_treino, kernel='rbf', C=1.0, gamma='scale', random_state=42):
    """
    Treina um classificador SVM.

    Args:
        X_treino (np.ndarray): Features de treino normalizadas
        y_treino (np.ndarray): Target de treino
        kernel (str): Tipo de kernel — 'linear', 'rbf', 'poly', 'sigmoid'
        C (float): Parâmetro de regularização (penalidade)
        gamma (str/float): Coeficiente do kernel para 'rbf', 'poly', 'sigmoid'
        random_state (int): Seed para reprodutibilidade

    Returns:
        SVC: Modelo SVM treinado
    """
    print("\n" + "="*70)
    print("ETAPA 3: TREINAMENTO DO SVM")
    print("="*70)

    svm = SVC(
        kernel=kernel,
        C=C,
        gamma=gamma,
        decision_function_shape='ovr',  # One-vs-Rest para multiclasse
        random_state=random_state,
        probability=True               # habilita predict_proba
    )

    svm.fit(X_treino, y_treino)

    print(f"\n✅ Modelo SVM treinado com sucesso!")
    print(f"   Kernel:                {kernel}")
    print(f"   C (regularização):     {C}")
    print(f"   Gamma:                 {gamma}")
    print(f"   Estratégia multiclasse: One-vs-Rest (OvR)")
    print(f"   Número de vetores de suporte por classe: {svm.n_support_}")
    print(f"   Total de vetores de suporte: {svm.n_support_.sum()}")

    return svm


# ============================================================================
# ETAPA 4: AVALIAÇÃO DO MODELO
# ============================================================================

def avaliar_modelo(svm, X_treino, y_treino, X_teste, y_teste, label_encoder):
    """
    Avalia o modelo SVM em treino e teste.
    """
    print("\n" + "="*70)
    print("ETAPA 4: AVALIAÇÃO DO MODELO")
    print("="*70)

    y_pred_treino = svm.predict(X_treino)
    y_pred_teste  = svm.predict(X_teste)

    # Métricas de Treino
    print("\n📊 MÉTRICAS DE TREINO:")
    print(f"   Acurácia:  {accuracy_score(y_treino, y_pred_treino):.4f}")
    print(f"   Precision: {precision_score(y_treino, y_pred_treino, average='weighted'):.4f}")
    print(f"   Recall:    {recall_score(y_treino, y_pred_treino, average='weighted'):.4f}")
    print(f"   F1-Score:  {f1_score(y_treino, y_pred_treino, average='weighted'):.4f}")

    # Métricas de Teste
    print("\n📊 MÉTRICAS DE TESTE:")
    acuracia  = accuracy_score(y_teste, y_pred_teste)
    precision = precision_score(y_teste, y_pred_teste, average='weighted')
    recall    = recall_score(y_teste, y_pred_teste, average='weighted')
    f1        = f1_score(y_teste, y_pred_teste, average='weighted')

    print(f"   Acurácia:  {acuracia:.4f}")
    print(f"   Precision: {precision:.4f}")
    print(f"   Recall:    {recall:.4f}")
    print(f"   F1-Score:  {f1:.4f}")

    # Classification Report
    print("\n📋 RELATÓRIO DE CLASSIFICAÇÃO (TESTE):")
    report = classification_report(y_teste, y_pred_teste,
                                    target_names=label_encoder.classes_)
    print(report)

    # Validação cruzada (5-fold) no conjunto de treino
    scores_cv = cross_val_score(svm, X_treino, y_treino, cv=5, scoring='accuracy')
    print(f"\n🔁 Validação Cruzada (5-fold) — Treino:")
    print(f"   Acurácias: {scores_cv.round(4)}")
    print(f"   Média:     {scores_cv.mean():.4f} (±{scores_cv.std():.4f})")

    # Matriz de Confusão
    cm = confusion_matrix(y_teste, y_pred_teste)

    fig, ax = plt.subplots(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                   display_labels=label_encoder.classes_)
    disp.plot(ax=ax, cmap='Blues', values_format='d')
    ax.set_title('Matriz de Confusão — SVM (Conjunto de Teste)',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig('svm_confusion_matrix.png', dpi=300, bbox_inches='tight')
    print("\n✅ Matriz de confusão salva como 'svm_confusion_matrix.png'")
    plt.show()

    return y_pred_teste


# ============================================================================
# ETAPA 5: FRONTEIRAS DE DECISÃO (2 atributos mais importantes)
# ============================================================================

def plotar_fronteiras_decisao(X_treino_scaled, y_treino, X_teste_scaled, y_teste,
                               label_encoder, kernels=None):
    """
    Plota as fronteiras de decisão do SVM para diferentes kernels,
    usando os 2 primeiros atributos normalizados (peso e diâmetro).

    Args:
        X_treino_scaled (np.ndarray): Features de treino normalizadas
        y_treino (np.ndarray): Target de treino
        X_teste_scaled (np.ndarray): Features de teste normalizadas
        y_teste (np.ndarray): Target de teste
        label_encoder (LabelEncoder): Encoder das classes
        kernels (list): Lista de kernels a comparar
    """
    print("\n" + "="*70)
    print("ETAPA 5: FRONTEIRAS DE DECISÃO (peso x diâmetro)")
    print("="*70)

    if kernels is None:
        kernels = ['linear', 'rbf', 'poly']

    # Usar apenas as 2 primeiras features para visualização 2D
    X_treino_2d = X_treino_scaled[:, :2]
    X_teste_2d  = X_teste_scaled[:, :2]

    fig, axes = plt.subplots(1, len(kernels), figsize=(6 * len(kernels), 5))
    fig.suptitle('Fronteiras de Decisão do SVM — peso vs diâmetro',
                 fontsize=15, fontweight='bold')

    cores_classes = ['#E74C3C', '#2ECC71', '#3498DB']
    nomes_classes = label_encoder.classes_

    for ax, kernel in zip(axes, kernels):
        svm_2d = SVC(kernel=kernel, C=1.0, gamma='scale', random_state=42)
        svm_2d.fit(X_treino_2d, y_treino)

        DecisionBoundaryDisplay.from_estimator(
            svm_2d, X_treino_2d,
            response_method='predict',
            ax=ax, alpha=0.3,
            cmap=plt.cm.coolwarm
        )

        for i, (cor, nome) in enumerate(zip(cores_classes, nomes_classes)):
            mask_treino = y_treino == i
            mask_teste  = y_teste == i
            ax.scatter(X_treino_2d[mask_treino, 0], X_treino_2d[mask_treino, 1],
                       c=cor, marker='o', s=50, alpha=0.7, label=f'{nome} (treino)')
            ax.scatter(X_teste_2d[mask_teste, 0], X_teste_2d[mask_teste, 1],
                       c=cor, marker='*', s=120, edgecolors='black',
                       linewidths=0.5, label=f'{nome} (teste)')

        acuracia = svm_2d.score(X_teste_2d, y_teste)
        ax.set_title(f'Kernel: {kernel}\nAcurácia (2D): {acuracia:.3f}', fontweight='bold')
        ax.set_xlabel('peso (normalizado)')
        ax.set_ylabel('diâmetro (normalizado)')
        ax.legend(fontsize=7, loc='upper right')

    plt.tight_layout()
    plt.savefig('svm_fronteiras_decisao.png', dpi=300, bbox_inches='tight')
    print("✅ Fronteiras de decisão salvas como 'svm_fronteiras_decisao.png'")
    plt.show()


# ============================================================================
# ETAPA 6: COMPARAÇÃO DE KERNELS
# ============================================================================

def comparar_kernels(X_treino, y_treino, X_teste, y_teste, label_encoder):
    """
    Compara o desempenho do SVM com diferentes kernels.

    Args:
        X_treino, X_teste, y_treino, y_teste: Dados normalizados de treino/teste
        label_encoder (LabelEncoder): Encoder das classes
    """
    print("\n" + "="*70)
    print("ETAPA 6: COMPARAÇÃO DE KERNELS")
    print("="*70)

    kernels = ['linear', 'rbf', 'poly', 'sigmoid']
    resultados = {}

    for kernel in kernels:
        svm_k = SVC(kernel=kernel, C=1.0, gamma='scale', random_state=42, probability=True)
        svm_k.fit(X_treino, y_treino)
        y_pred = svm_k.predict(X_teste)

        resultados[kernel] = {
            'Acurácia':  accuracy_score(y_teste, y_pred),
            'Precision': precision_score(y_teste, y_pred, average='weighted'),
            'Recall':    recall_score(y_teste, y_pred, average='weighted'),
            'F1-Score':  f1_score(y_teste, y_pred, average='weighted'),
        }

    df_resultados = pd.DataFrame(resultados).T
    print("\n📊 TABELA COMPARATIVA POR KERNEL:")
    print(df_resultados.to_string(float_format='{:.4f}'.format))

    # Gráfico comparativo
    metricas = list(list(resultados.values())[0].keys())
    x = np.arange(len(metricas))
    largura = 0.20
    cores = ['#E74C3C', '#3498DB', '#2ECC71', '#F39C12']

    fig, ax = plt.subplots(figsize=(12, 6))

    for i, (kernel, res) in enumerate(resultados.items()):
        valores = [res[m] for m in metricas]
        barras = ax.bar(x + i * largura, valores, largura,
                        label=f'kernel={kernel}', color=cores[i], alpha=0.85)
        for barra, val in zip(barras, valores):
            ax.text(barra.get_x() + barra.get_width()/2, barra.get_height() + 0.005,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=8, fontweight='bold')

    ax.set_xlabel('Métricas', fontweight='bold')
    ax.set_ylabel('Valor', fontweight='bold')
    ax.set_title('Comparação de Kernels — SVM', fontsize=14, fontweight='bold')
    ax.set_xticks(x + largura * 1.5)
    ax.set_xticklabels(metricas)
    ax.set_ylim(0, 1.15)
    ax.legend()
    ax.grid(axis='y', alpha=0.4)

    plt.tight_layout()
    plt.savefig('svm_comparacao_kernels.png', dpi=300, bbox_inches='tight')
    print("\n✅ Gráfico de comparação de kernels salvo como 'svm_comparacao_kernels.png'")
    plt.show()

    return resultados


# ============================================================================
# ETAPA 7: OTIMIZAÇÃO DE HIPERPARÂMETROS COM GridSearchCV
# ============================================================================

def otimizar_hiperparametros(X_treino, y_treino):
    """
    Realiza busca em grade (GridSearchCV) para encontrar os melhores
    hiperparâmetros do SVM.

    Args:
        X_treino (np.ndarray): Features de treino normalizadas
        y_treino (np.ndarray): Target de treino

    Returns:
        dict: Melhores parâmetros encontrados
    """
    print("\n" + "="*70)
    print("ETAPA 7: OTIMIZAÇÃO DE HIPERPARÂMETROS (GridSearchCV)")
    print("="*70)

    param_grid = {
        'C':      [0.1, 1, 10, 100],
        'kernel': ['linear', 'rbf', 'poly'],
        'gamma':  ['scale', 'auto', 0.01, 0.1],
    }

    svm_grid = SVC(random_state=42, probability=True)
    grid_search = GridSearchCV(
        svm_grid, param_grid,
        cv=5,
        scoring='accuracy',
        n_jobs=-1,
        verbose=1
    )

    print("\n🔍 Iniciando busca em grade (GridSearchCV)...")
    grid_search.fit(X_treino, y_treino)

    print(f"\n✅ Busca concluída!")
    print(f"\n🏆 Melhores hiperparâmetros encontrados:")
    for param, valor in grid_search.best_params_.items():
        print(f"   {param}: {valor}")
    print(f"\n   Melhor acurácia (CV): {grid_search.best_score_:.4f}")

    return grid_search.best_params_, grid_search.best_estimator_


# ============================================================================
# ETAPA 8: COMPARAÇÃO SVM vs FLORESTA ALEATÓRIA vs ÁRVORE DE DECISÃO
# ============================================================================

def comparar_modelos(X_treino_scaled, y_treino, X_teste_scaled, y_teste,
                     X_treino_raw, y_treino_raw, X_teste_raw, y_teste_raw,
                     melhores_params, label_encoder, random_state=42):
    """
    Compara SVM (otimizado) com Floresta Aleatória e Árvore de Decisão.
    """
    print("\n" + "="*70)
    print("ETAPA 8: COMPARAÇÃO FINAL — SVM vs Floresta Aleatória vs Árvore de Decisão")
    print("="*70)

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.tree import DecisionTreeClassifier

    modelos = {
        'SVM (otimizado)':     SVC(**melhores_params, random_state=random_state),
        'Floresta Aleatória':  RandomForestClassifier(n_estimators=100, max_depth=4,
                                                       random_state=random_state),
        'Árvore de Decisão':   DecisionTreeClassifier(max_depth=4,
                                                       random_state=random_state),
    }

    # SVM usa dados normalizados; árvore/floresta podem usar dados originais
    conjuntos = {
        'SVM (otimizado)':     (X_treino_scaled, X_teste_scaled),
        'Floresta Aleatória':  (X_treino_raw,    X_teste_raw),
        'Árvore de Decisão':   (X_treino_raw,    X_teste_raw),
    }

    resultados = {}
    for nome, modelo in modelos.items():
        X_tr, X_te = conjuntos[nome]
        modelo.fit(X_tr, y_treino)
        y_pred = modelo.predict(X_te)
        resultados[nome] = {
            'Acurácia':  accuracy_score(y_teste, y_pred),
            'Precision': precision_score(y_teste, y_pred, average='weighted'),
            'Recall':    recall_score(y_teste, y_pred, average='weighted'),
            'F1-Score':  f1_score(y_teste, y_pred, average='weighted'),
        }

    df_resultados = pd.DataFrame(resultados).T
    print("\n📊 TABELA COMPARATIVA FINAL:")
    print(df_resultados.to_string(float_format='{:.4f}'.format))

    # Gráfico
    metricas = list(list(resultados.values())[0].keys())
    x = np.arange(len(metricas))
    largura = 0.25
    cores = ['#8E44AD', '#55A868', '#4C72B0']

    fig, ax = plt.subplots(figsize=(11, 6))

    for i, (nome, res) in enumerate(resultados.items()):
        valores = [res[m] for m in metricas]
        barras = ax.bar(x + i * largura, valores, largura,
                        label=nome, color=cores[i], alpha=0.85)
        for barra, val in zip(barras, valores):
            ax.text(barra.get_x() + barra.get_width()/2, barra.get_height() + 0.005,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

    ax.set_xlabel('Métricas', fontweight='bold')
    ax.set_ylabel('Valor', fontweight='bold')
    ax.set_title('Comparação Final: SVM vs Floresta Aleatória vs Árvore de Decisão',
                 fontsize=13, fontweight='bold')
    ax.set_xticks(x + largura)
    ax.set_xticklabels(metricas)
    ax.set_ylim(0, 1.15)
    ax.legend()
    ax.grid(axis='y', alpha=0.4)

    plt.tight_layout()
    plt.savefig('svm_comparacao_final.png', dpi=300, bbox_inches='tight')
    print("\n✅ Gráfico comparativo final salvo como 'svm_comparacao_final.png'")
    plt.show()


# ============================================================================
# FUNÇÃO PRINCIPAL — PIPELINE COMPLETA
# ============================================================================

def executar_pipeline_completa():
    """
    Executa a pipeline completa de classificação com SVM.
    """
    print("\n" + "="*70)
    print("🤖⚡ PIPELINE COMPLETA — SVM (Support Vector Machine) ⚡🤖")
    print("="*70)

    caminho_csv = 'Avocado.csv'

    # ETAPA 1: Carregamento e Análise Exploratória
    df = carregar_e_explorar_dados(caminho_csv)
    plotar_distribuicoes(df)

    # ETAPA 2: Pré-processamento + normalização (essencial para SVM)
    (X_treino_scaled, X_teste_scaled,
     y_treino, y_teste, le, scaler,
     X_treino_raw, X_teste_raw) = preprocessar_dados(df)

    # ETAPA 3: Treinamento do SVM com kernel RBF (padrão)
    svm = treinar_svm(X_treino_scaled, y_treino,
                      kernel='rbf', C=1.0, gamma='scale')

    # ETAPA 4: Avaliação
    avaliar_modelo(svm, X_treino_scaled, y_treino,
                   X_teste_scaled, y_teste, le)

    # ETAPA 5: Fronteiras de Decisão (visualização 2D)
    plotar_fronteiras_decisao(X_treino_scaled, y_treino,
                              X_teste_scaled, y_teste, le)

    # ETAPA 6: Comparação de Kernels
    comparar_kernels(X_treino_scaled, y_treino,
                     X_teste_scaled, y_teste, le)

    # ETAPA 7: Otimização de Hiperparâmetros
    melhores_params, melhor_svm = otimizar_hiperparametros(X_treino_scaled, y_treino)

    print("\n📊 Reavaliando com o modelo otimizado no conjunto de teste:")
    avaliar_modelo(melhor_svm, X_treino_scaled, y_treino,
                   X_teste_scaled, y_teste, le)

    # ETAPA 8: Comparação final com outros modelos
    comparar_modelos(
        X_treino_scaled, y_treino, X_teste_scaled, y_teste,
        X_treino_raw, y_treino, X_teste_raw, y_teste,
        melhores_params, le
    )

    # Resumo Final
    print("\n" + "="*70)
    print("✅ PIPELINE COMPLETA FINALIZADA COM SUCESSO!")
    print("="*70)
    print("\n📁 Arquivos gerados:")
    print("   • svm_distribuicoes_por_classe.png")
    print("   • svm_confusion_matrix.png")
    print("   • svm_fronteiras_decisao.png")
    print("   • svm_comparacao_kernels.png")
    print("   • svm_comparacao_final.png")
    print("\n💡 Observações importantes sobre o SVM:")
    print("   • Normalização com StandardScaler é OBRIGATÓRIA para o SVM")
    print("   • Kernel RBF geralmente tem melhor desempenho para dados não-lineares")
    print("   • GridSearchCV encontrou os melhores hiperparâmetros C, kernel e gamma")
    print("   • Estratégia One-vs-Rest (OvR) utilizada para classificação multiclasse")
    print("\n" + "="*70 + "\n")


# ============================================================================
# PONTO DE ENTRADA
# ============================================================================

if __name__ == "__main__":
    executar_pipeline_completa()
