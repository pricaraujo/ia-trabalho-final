import os
import cv2
import numpy as np
import kagglehub
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

def extract_features(image_path):
    """
    Extrai características biológicas relevantes da folha:
    1. Histograma de Cores no espaço HSV (captura coloração de necroses/cloroses).
    2. Variância do Laplaciano (captura rugosidade e quebras de textura da praga).
    """
    image = cv2.imread(image_path)
    if image is None:
        return None
    
    # Redimensionamento padrão para consistência dimensional
    image = cv2.resize(image, (128, 128))
    
    # --- Engenharia de Características: Cor ---
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
    cv2.normalize(hist, hist)
    color_features = hist.flatten()
    
    # --- Engenharia de Características: Textura ---
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    laplacian_var = np.array([cv2.Laplacian(gray, cv2.CV_64F).var()])
    
    # Concatenação dos vetores de características (Early Fusion)
    return np.hstack([color_features, laplacian_var])

def load_dataset(dataset_path):
    """
    Varre o diretório do dataset estruturado em classes (uma pasta por doença).
    Ignora subpastas de sistema ou duplicadas.
    """
    X = []
    y = []
    actual_class_names = []
    
    # Filtra apenas diretórios reais e ignora pastas de metadados ou duplicadas
    raw_class_names = sorted([
        d for d in os.listdir(dataset_path) 
        if os.path.isdir(os.path.join(dataset_path, d)) and d.lower() != 'plantvillage'
    ])
    
    print("[INFO] Iniciando extração de características...")
    for class_name in raw_class_names:
        class_dir = os.path.join(dataset_path, class_name)
        class_samples = []
        
        for img_name in os.listdir(class_dir):
            # Valida extensões de imagem comuns para evitar leitura de subdiretórios
            if not img_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')):
                continue
                
            img_path = os.path.join(class_dir, img_name)
            features = extract_features(img_path)
            if features is not None:
                class_samples.append(features)
                
        # Só mapeia e valida a classe se ela contiver imagens processadas com sucesso
        if len(class_samples) > 0:
            X.extend(class_samples)
            y.extend([len(actual_class_names)] * len(class_samples))
            print(f" -> Processando classe: {class_name} ({len(class_samples)} imagens)")
            actual_class_names.append(class_name)
                
    return np.array(X), np.array(y), actual_class_names

def pipeline_principal(dataset_path):
    X, y, class_names = load_dataset(dataset_path)
        
    print(f"\n[INFO] Dataset carregado com sucesso.")
    print(f"Dimensões de X: {X.shape} | Dimensões de y: {y.shape}")
    print(f"Classes identificadas: {class_names}\n")
    
    if len(X) == 0:
        print("[ERRO] Nenhuma imagem foi processada. Verifique os caminhos das pastas.")
        return
    
    # Definição dos modelos alinhados com a justificativa teórica
    models = {
        'Regressão Logística (Baseline)': LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42),
        'Random Forest (Ensemble)': RandomForestClassifier(n_estimators=150, class_weight='balanced', random_state=42),
        'XGBoost (Gradient Boosting)': XGBClassifier(eval_metric='mlogloss', random_state=42)
    }
    
    # Estratégia de Validação Rigorosa: Stratified K-Fold (5 dobras)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    resultados_finais = {}
    
    for model_name, model in models.items():
        print(f"=== Executando Validação Cruzada: {model_name} ===")
        fold_accuracies = []
        fold_f1_macros = []
        
        for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            
            # Padronização estatística das características (evita vazamento de dados entre os folds)
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            # Treinamento
            model.fit(X_train_scaled, y_train)
            
            # Predição
            y_pred = model.predict(X_test_scaled)
            
            # Métricas por fold
            acc = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred, average='macro')
            
            fold_accuracies.append(acc)
            fold_f1_macros.append(f1)
            
        print(f"-> Acurácia Média: {np.mean(fold_accuracies):.4f} (+/- {np.std(fold_accuracies):.4f})")
        print(f"-> F1-Score Médio: {np.mean(fold_f1_macros):.4f} (+/- {np.std(fold_f1_macros):.4f})\n")
        
        # Treinamento final escalado em todo o conjunto para gerar o relatório final interpretável
        scaler_global = StandardScaler()
        X_scaled = scaler_global.fit_transform(X)
        model.fit(X_scaled, y)
        y_pred_final = model.predict(X_scaled)
        resultados_finais[model_name] = classification_report(y, y_pred_final, target_names=class_names)

    # Exibe relatório final global para os slides
    print("==================================================")
    print("   RELATÓRIO DE DESEMPENHO COMPLETO")
    print("==================================================")
    for model_name, report in resultados_finais.items():
        print(f"\nModelo: {model_name}")
        print(report)

if __name__ == "__main__":
    print("[INFO] Iniciando o download do dataset via KaggleHub...")
    path = kagglehub.dataset_download("emmarex/plantdisease")
    print(f"[INFO] Download concluído! Arquivos salvos em: {path}")
    
    caminho_real = path
    pastas_na_raiz = os.listdir(path)
    
    if "PlantVillage" in pastas_na_raiz:
        caminho_real = os.path.join(path, "PlantVillage")
    elif "plantvillage" in pastas_na_raiz:
        caminho_real = os.path.join(path, "plantvillage")
        
    if "train" in os.listdir(caminho_real):
        caminho_real = os.path.join(caminho_real, "train")

    print(f"[INFO] Lendo imagens do diretório alvo: {caminho_real}")
    pipeline_principal(dataset_path=caminho_real)
