# Gaussian Mixture Model (GMM) - Spiegazione Didattica

## 1. Introduzione e Teoria

### Cos'è il Gaussian Mixture Model?
Il Gaussian Mixture Model (GMM) è un algoritmo di clustering probabilistico che assume che i dati siano generati da una miscela di diverse distribuzioni gaussiane (normali). Immagina di avere un insieme di punti che potrebbero provenire da diverse "nuvole" di dati, ognuna con le sue caratteristiche.

### Come funziona in modo semplice
Pensa a un gioco dove devi indovinare da quale scatola di caramelle proviene ogni caramella che assaggi. Ogni scatola ha un sapore caratteristico (dolce, aspro, salato) ma con qualche variazione. Il GMM fa qualcosa di simile:

1. **Inizializzazione**: Suppone che ci siano K scatole diverse (componenti)
2. **Stima**: Per ogni caramella (punto dati), calcola la probabilità che provenga da ogni scatola
3. **Aggiornamento**: Ricalcola le caratteristiche di ogni scatola basandosi sulle caramelle che probabilmente le appartengono
4. **Ripetizione**: Continua finché le stime non si stabilizzano

### Esempio pratico per principianti
Immagina di misurare l'altezza e il peso di 100 persone. Scopri che ci sono tre gruppi:
- Gruppo A: persone basse e leggere (bambini)
- Gruppo B: persone medie (adulti normali)
- Gruppo C: persone alte e pesanti (atleti)

Ogni gruppo ha una sua "nuvola" caratteristica di altezze e pesi. Il GMM identifica automaticamente queste nuvole.

### La matematica dietro il GMM
Il modello assume che ogni punto dati $x$ sia generato da una delle K distribuzioni gaussiane:

$$
p(x) = \sum_{k=1}^{K} \pi_k \cdot \mathcal{N}(x | \mu_k, \Sigma_k)
$$

Dove:
- $\pi_k$ è il peso della componente k-esima (quanto è grande quella "nuvola")
- $\mu_k$ è la media della componente k-esima (il centro della nuvola)
- $\Sigma_k$ è la matrice di covarianza della componente k-esima (la forma e orientamento della nuvola)
- $\mathcal{N}(x | \mu_k, \Sigma_k)$ è la distribuzione gaussiana multivariata

## 2. Dati Utilizzati (Input/Output)

### Il Dataset Wine
Lo script utilizza il dataset "Wine" di sklearn, che contiene analisi chimiche di vini provenienti da tre diversi coltivatori nella stessa regione italiana.

### Struttura dell'Input
- **13 features chimiche**: Alcol, Acido malico, Cenere, Alcalinità della cenere, Magnesio, Fenoli totali, Flavonoidi, Fenoli non flavonoidi, Proantocianine, Intensità del colore, Tonalità, OD280/OD315, Prolina
- **178 campioni** totali di vino
- **3 classi originali** (coltivatori 0, 1, 2)

### Esempio di dato grezzo
Un campione tipico potrebbe avere valori come:
- Alcol: 13.2%
- Acido malico: 2.43 g/L
- Fenoli totali: 2.14
- Prolina: 1065 mg/L
- ...e altre 9 misurazioni chimiche

### Output atteso
Il GMM cerca di raggruppare i vini in cluster basati sulle loro caratteristiche chimiche, idealmente corrispondenti ai tre coltivatori originali.

## 3. Analisi del Codice

### Preprocessing e Divisione dei Dati

```python
# Divisione in training e test set (80% training, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
```
Il dataset viene diviso mantenendo la proporzione originale delle classi (`stratify=y`). Questo è importante perché abbiamo solo 178 campioni.

```python
# Scaling delle feature per GMM (sensibile alla scala)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```
Il GMM è sensibile alla scala delle features perché usa distanze euclidee. Lo scaling standardizza i dati sottraendo la media e dividendo per la deviazione standard:

$$
x_{scaled} = \frac{x - \mu}{\sigma}
$$

### Selezione del Numero Ottimale di Cluster

```python
# Determinazione del numero ottimale di componenti usando il criterio BIC
bic_scores = []
n_components_range = range(1, 11)
for n_components in n_components_range:
    gmm = GaussianMixture(n_components=n_components, covariance_type='full', random_state=42, n_init=10)
    gmm.fit(X_train_scaled)
    bic_scores.append(gmm.bic(X_train_scaled))
```

Il **Bayesian Information Criterion (BIC)** penalizza modelli troppo complessi. Cerchiamo il valore minimo:

$$
BIC = -2 \cdot \log(L) + k \cdot \log(n)
$$

Dove:
- $L$ è la verosimiglianza del modello
- $k$ è il numero di parametri
- $n$ è il numero di campioni

### Addestramento del Modello Finale

```python
final_gmm = GaussianMixture(n_components=optimal_n_components, covariance_type='full', random_state=42, n_init=20)
final_gmm.fit(X_train_scaled)
```

- `covariance_type='full'`: Ogni componente ha la sua matrice di covarianza completa
- `n_init=20`: Il modello viene inizializzato 20 volte per evitare minimi locali

### Valutazione del Clustering

**Metriche interne** (senza conoscere le etichette reali):
- **Silhouette Score**: Misura quanto bene i punti si adattano al proprio cluster rispetto agli altri cluster
- **Calinski-Harabasz Index**: Rapporto tra dispersione tra cluster e dispersione dentro i cluster
- **Davies-Bouldin Index**: Misura la similarità media tra cluster

**Metrica esterna** (con etichette reali):
```python
def cluster_purity(labels_true, labels_pred):
    contingency_matrix = pd.crosstab(labels_true, labels_pred)
    purity = np.sum(np.amax(contingency_matrix, axis=0)) / np.sum(contingency_matrix.values)
    return purity
```

La purezza misura quanto bene i cluster corrispondono alle classi reali. Per ogni cluster, prendiamo la classe maggioritaria e calcoliamo la proporzione di punti correttamente classificati.

### Visualizzazione

```python
# Proiezione in 2D usando PCA
pca = PCA(n_components=2)
X_train_pca = pca.fit_transform(X_train_scaled)
```

Dato che i dati hanno 13 dimensioni, usiamo la PCA per proiettarli in 2D e visualizzare i cluster. La PCA trova le direzioni di massima varianza:

$$
X_{pca} = X \cdot W
$$

Dove $W$ contiene gli autovettori della matrice di covarianza.

### Interpretazione dei Risultati

I parametri del modello finale ci dicono le caratteristiche di ogni cluster:
```python
for i, mean in enumerate(final_gmm.means_[:, :2]):
    print(f"Componente {i}: [{mean[0]:.4f}, {mean[1]:.4f}]")
```

Queste medie rappresentano i "centri" dei cluster nello spazio delle features scalate, che possiamo interpretare come profili chimici caratteristici di ogni tipo di vino.