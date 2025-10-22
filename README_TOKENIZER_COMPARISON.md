# 🔬 Comparaison des Tokenizers AG-BPE vs BPE

Ce projet compare les performances de deux tokenizers différents :
- **AG-BPE** : Tokenizer avec attention guidée et tokens contextuels
- **BPE Standard** : Tokenizer BPE classique de la bibliothèque HuggingFace

## 📋 Prérequis

```bash
pip install torch tokenizers numpy tqdm matplotlib
```

## 🚀 Utilisation

### Étape 1 : Préparer les données

Créez un dossier `data/` contenant vos fichiers texte `.txt` :

```bash
mkdir -p data
# Ajoutez vos fichiers .txt dans ce dossier
```

### Étape 2 : Entraîner le tokenizer BPE

```bash
python train_bpe_tokenizer.py
```

Ce script va :
- ✅ Entraîner un tokenizer BPE avec **18 000 tokens** (même taille que AG-BPE)
- ✅ Utiliser les mêmes special tokens : `<pad>`, `<unk>`, `<bos>`, `<eos>`
- ✅ Sauvegarder le tokenizer dans `bpe_tokenizer_18k.json`

### Étape 3 : Comparer les tokenizers

```bash
python compare_tokenizers.py
```

Ce script va :
- 🔄 Charger les deux tokenizers (BPE et AG-BPE)
- 🔄 Entraîner deux modèles GPT identiques avec chaque tokenizer
- 🔄 Tester sur plusieurs tailles de datasets : 1MB, 5MB, 10MB, 20MB
- 📊 Générer des graphiques de comparaison
- 💾 Sauvegarder les résultats

## 📊 Résultats

### Fichiers générés

Après l'exécution, vous obtiendrez :

#### Tokenizers
- `bpe_tokenizer_18k.json` - Tokenizer BPE standard (18k tokens)
- `ag_bpe_tokenizer_v4.json` - Tokenizer AG-BPE existant (18k tokens)

#### Modèles entraînés
- `model_BPE_{X}MB.pth` - Modèles BPE pour chaque taille
- `model_AGBPE_{X}MB.pth` - Modèles AG-BPE pour chaque taille

#### Checkpoints
- `checkpoint_BPE_{X}MB.pkl` - Résultats intermédiaires BPE
- `checkpoint_AGBPE_{X}MB.pkl` - Résultats intermédiaires AG-BPE

#### Graphiques
- `comparison_{X}MB.png` - Comparaison pour chaque taille de dataset
- `tokenizer_comparison_complete.png` - Comparaison globale finale

#### Résultats finaux
- `tokenizer_comparison_results.pkl` - Tous les résultats (format pickle)

## 📈 Métriques comparées

Le script compare plusieurs métriques :

1. **Test Loss** : Perte sur l'ensemble de test (plus bas = meilleur)
2. **Perplexity** : Perplexité du modèle (plus bas = meilleur)
3. **Generalization Score** : Score de généralisation (plus haut = meilleur)
4. **Overfitting** : Niveau de surapprentissage (plus bas = meilleur)

## 🎯 Configuration

### Paramètres du modèle (identiques pour les deux tokenizers)

- **Architecture** : GPT from scratch avec RoPE
- **Embedding dimension** : 768
- **Nombre de couches** : 6
- **Nombre de têtes d'attention** : 12
- **Longueur maximale** : 512 tokens
- **Dropout** : Adaptatif selon la taille du dataset
- **Learning rate** : Adaptatif selon la taille du dataset

### Tailles de datasets testées

- 1 MB
- 5 MB
- 10 MB
- 20 MB

## 🔍 Caractéristiques des tokenizers

### BPE Standard
- ✅ Vocabulaire : 18 000 tokens
- ✅ Algorithme : Byte-Pair Encoding classique
- ✅ Pre-tokenization : Whitespace
- ✅ Special tokens : `<pad>`, `<unk>`, `<bos>`, `<eos>`

### AG-BPE (Attention-Guided BPE)
- ✅ Vocabulaire : 18 000 tokens
- ✅ Algorithme : BPE avec attention guidée
- ✅ **Tokens contextuels** : Inclut des tokens avec espaces (ex: " précis", " réalise")
- ✅ Special tokens : `<pad>`, `<unk>`, `<bos>`, `<eos>`
- ✅ Configuration attention :
  - Dimension : 768
  - Têtes : 12
  - Couches encoder : 6

## 🏆 Interprétation des résultats

### Graphiques individuels (comparison_XMB.png)

1. **Training Curves** : Évolution des loss pendant l'entraînement
2. **Perplexity Comparison** : Comparaison des perplexités
3. **Metrics Comparison** : Barres comparatives des métriques
4. **Summary** : Résumé textuel avec le gagnant

### Graphique final (tokenizer_comparison_complete.png)

1. **Test Loss Comparison** : Évolution selon la taille du dataset
2. **Perplexity Comparison** : Perplexités pour chaque taille
3. **Generalization Comparison** : Scores de généralisation
4. **Overfitting Comparison** : Niveaux d'overfitting
5. **Winner Count** : Nombre de victoires de chaque tokenizer
6. **Overall Summary** : Champion global

## 💡 Points clés à observer

1. **Tokens contextuels** : L'AG-BPE inclut des tokens avec espaces qui peuvent améliorer la compréhension du contexte
2. **Efficacité de tokenization** : Comparer le nombre de tokens nécessaires pour encoder le même texte
3. **Performance** : Quel tokenizer donne les meilleurs résultats sur différentes tailles de datasets
4. **Généralisation** : Quel tokenizer généralise mieux sur de nouvelles données

## 🛠️ Personnalisation

Pour modifier les paramètres, éditez les constantes dans `compare_tokenizers.py` :

```python
DATASET_SIZES_MB = [1, 5, 10, 20]  # Tailles à tester
MAX_LENGTH = 512                     # Longueur max des séquences
BATCH_SIZE = 16                      # Taille des batchs
MAX_EPOCHS = 20                      # Nombre max d'époques
```

## 📝 Exemple de sortie

```
🎯 STARTING TOKENIZER COMPARISON
================================================================
Comparing: BPE (18000 tokens) vs AG-BPE (18000 tokens)

📦 1MB:
   BPE:    Loss=3.245, PPL=25.6, Gen=45.2
   AG-BPE: Loss=3.156, PPL=23.5, Gen=47.8
   🏆 Winner: AG-BPE

📦 5MB:
   BPE:    Loss=2.987, PPL=19.8, Gen=52.1
   AG-BPE: Loss=2.923, PPL=18.6, Gen=54.3
   🏆 Winner: AG-BPE
...
```

## 🐛 Dépannage

### Erreur : "data folder not found"
→ Créez un dossier `data/` avec vos fichiers `.txt`

### Erreur : "BPE tokenizer not found"
→ Exécutez d'abord `python train_bpe_tokenizer.py`

### Erreur : "Not enough texts for train/val/test split"
→ Ajoutez plus de fichiers texte dans le dossier `data/`

### Out of memory (OOM)
→ Réduisez `BATCH_SIZE` dans `compare_tokenizers.py`

## 📚 Références

- **Architecture** : GPT avec Rotary Position Embeddings (RoPE)
- **BPE** : [Byte-Pair Encoding (Sennrich et al., 2016)](https://arxiv.org/abs/1508.07909)
- **Tokenizers** : [HuggingFace Tokenizers](https://github.com/huggingface/tokenizers)

## 📧 Support

Pour toute question ou problème, vérifiez que :
- ✅ Vous avez des fichiers `.txt` dans le dossier `data/`
- ✅ Le tokenizer BPE a été entraîné avec `train_bpe_tokenizer.py`
- ✅ Le tokenizer AG-BPE (`ag_bpe_tokenizer_v4.json`) est présent
- ✅ Vous avez suffisamment de mémoire GPU/CPU disponible

---

**Note** : Ce projet utilise exactement la même logique d'entraînement que `train.py` pour garantir une comparaison équitable entre les deux tokenizers.
