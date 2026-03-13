import numpy as np
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
import matplotlib.pyplot as plt
import seaborn as sns

# Caricamento del dataset Wine, ideale per clustering con GMM
# Contiene misurazioni chimiche di vini provenienti da tre coltivatori diversi
data = load_wine()
X = data.data
y = data.target  # Etichette di coltivazione originali (per validazione esterna)

# Divisione in training e test set (il test set viene usato per valutare il clustering finale)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Preprocessing: scaling delle feature per GMM (sensibile alla scala)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Determinazione del numero ottimale di componenti usando il criterio BIC
bic_scores = []
n_components_range = range(1, 11)
for n_components in n_components_range:
    gmm = GaussianMixture(n_components=n_components, covariance_type='full', random_state=42, n_init=10)
    gmm.fit(X_train_scaled)
    bic_scores.append(gmm.bic(X_train_scaled))

# Selezione del numero di componenti con il BIC minimo
optimal_n_components = n_components_range[np.argmin(bic_scores)]

# Addestramento del GMM finale con il numero ottimale di componenti
final_gmm = GaussianMixture(n_components=optimal_n_components, covariance_type='full', random_state=42, n_init=20)
final_gmm.fit(X_train_scaled)

# Predizione dei cluster sul training set
train_cluster_labels = final_gmm.predict(X_train_scaled)

# Valutazione interna del clustering sul training set
silhouette = silhouette_score(X_train_scaled, train_cluster_labels)
calinski_harabasz = calinski_harabasz_score(X_train_scaled, train_cluster_labels)
davies_bouldin = davies_bouldin_score(X_train_scaled, train_cluster_labels)

print(f"Numero ottimale di componenti (cluster) determinato dal BIC: {optimal_n_components}")
print(f"Metriche di valutazione interna sul training set:")
print(f"  Silhouette Score: {silhouette:.4f}")
print(f"  Calinski-Harabasz Index: {calinski_harabasz:.4f}")
print(f"  Davies-Bouldin Index: {davies_bouldin:.4f}")

# Valutazione esterna: confronto con le etichette reali (solo per dataset con ground truth)
# Calcolo della purezza del cluster
def cluster_purity(labels_true, labels_pred):
    contingency_matrix = pd.crosstab(labels_true, labels_pred)
    purity = np.sum(np.amax(contingency_matrix, axis=0)) / np.sum(contingency_matrix.values)
    return purity

purity_score = cluster_purity(y_train, train_cluster_labels)
print(f"Purezza del clustering (training set): {purity_score:.4f}")

# Applicazione del modello addestrato al test set
test_cluster_labels = final_gmm.predict(X_test_scaled)
test_purity = cluster_purity(y_test, test_cluster_labels)
print(f"Purezza del clustering (test set): {test_purity:.4f}")

# Visualizzazione dei risultati (proiezione in 2D usando le prime due componenti principali)
from sklearn.decomposition import PCA

pca = PCA(n_components=2)
X_train_pca = pca.fit_transform(X_train_scaled)

plt.figure(figsize=(12, 5))

# Plot dei cluster predetti
plt.subplot(1, 2, 1)
scatter = plt.scatter(X_train_pca[:, 0], X_train_pca[:, 1], c=train_cluster_labels, cmap='viridis', edgecolor='k', s=50)
plt.title(f'Cluster Predetti dal GMM (k={optimal_n_components})')
plt.xlabel('Componente Principale 1')
plt.ylabel('Componente Principale 2')
plt.colorbar(scatter, label='Cluster ID')

# Plot delle etichette reali per confronto
plt.subplot(1, 2, 2)
scatter_real = plt.scatter(X_train_pca[:, 0], X_train_pca[:, 1], c=y_train, cmap='viridis', edgecolor='k', s=50)
plt.title('Etichette Reali (Coltivatore)')
plt.xlabel('Componente Principale 1')
plt.ylabel('Componente Principale 2')
plt.colorbar(scatter_real, label='Coltivatore ID')

plt.tight_layout()
plt.show()

# Visualizzazione dell'andamento del BIC per la scelta del numero di componenti
plt.figure(figsize=(8, 5))
plt.plot(n_components_range, bic_scores, marker='o', linestyle='--')
plt.axvline(x=optimal_n_components, color='r', linestyle=':', label=f'k ottimale = {optimal_n_components}')
plt.title('Selezione del numero di componenti usando BIC')
plt.xlabel('Numero di componenti')
plt.ylabel('BIC (Bayesian Information Criterion)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# Stampa dei parametri del modello (medie delle componenti) per le prime due feature
print("\nMedie delle componenti (prime due feature scalate):")
for i, mean in enumerate(final_gmm.means_[:, :2]):
    print(f"  Componente {i}: [{mean[0]:.4f}, {mean[1]:.4f}]")