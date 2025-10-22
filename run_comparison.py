#!/usr/bin/env python3
"""
Script tout-en-un pour comparer les tokenizers AG-BPE et BPE.

Ce script :
1. Vérifie que les données sont présentes
2. Entraîne le tokenizer BPE si nécessaire
3. Lance la comparaison complète
"""

import os
import sys
import subprocess


def check_data_folder():
    """Vérifie que le dossier data existe et contient des fichiers .txt"""
    if not os.path.exists('data'):
        print("❌ Erreur : Le dossier 'data' n'existe pas !")
        print("\n💡 Pour créer le dossier et ajouter des données :")
        print("   mkdir data")
        print("   # Copiez vos fichiers .txt dans le dossier data/")
        return False

    txt_files = [f for f in os.listdir('data') if f.endswith('.txt')]
    if not txt_files:
        print("❌ Erreur : Le dossier 'data' ne contient aucun fichier .txt !")
        print("\n💡 Ajoutez des fichiers texte (.txt) dans le dossier data/")
        return False

    print(f"✅ Dossier data trouvé avec {len(txt_files)} fichiers .txt")
    return True


def check_agbpe_tokenizer():
    """Vérifie que le tokenizer AG-BPE existe"""
    if not os.path.exists('ag_bpe_tokenizer_v4.json'):
        print("❌ Erreur : Le tokenizer AG-BPE (ag_bpe_tokenizer_v4.json) n'existe pas !")
        return False

    print("✅ Tokenizer AG-BPE trouvé")
    return True


def train_bpe_tokenizer():
    """Entraîne le tokenizer BPE si nécessaire"""
    if os.path.exists('bpe_tokenizer_18k.json'):
        print("✅ Tokenizer BPE déjà entraîné")
        return True

    print("\n🔧 Entraînement du tokenizer BPE...")
    print("="*60)

    try:
        result = subprocess.run(
            [sys.executable, 'train_bpe_tokenizer.py'],
            check=True,
            capture_output=False
        )
        print("\n✅ Tokenizer BPE entraîné avec succès !")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Erreur lors de l'entraînement du tokenizer BPE : {e}")
        return False


def run_comparison():
    """Lance la comparaison des tokenizers"""
    print("\n🔬 Lancement de la comparaison des tokenizers...")
    print("="*60)

    try:
        result = subprocess.run(
            [sys.executable, 'compare_tokenizers.py'],
            check=True,
            capture_output=False
        )
        print("\n✅ Comparaison terminée avec succès !")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Erreur lors de la comparaison : {e}")
        return False


def main():
    print("="*60)
    print("🚀 COMPARAISON AUTOMATIQUE AG-BPE vs BPE")
    print("="*60)
    print()

    # Étape 1 : Vérifier les données
    print("📋 Étape 1/3 : Vérification des données...")
    if not check_data_folder():
        return 1

    # Étape 2 : Vérifier AG-BPE
    print("\n📋 Étape 2/3 : Vérification du tokenizer AG-BPE...")
    if not check_agbpe_tokenizer():
        return 1

    # Étape 3 : Entraîner BPE
    print("\n📋 Étape 3/3 : Préparation du tokenizer BPE...")
    if not train_bpe_tokenizer():
        return 1

    # Étape 4 : Lancer la comparaison
    print("\n🎯 Lancement de la comparaison complète...")
    if not run_comparison():
        return 1

    # Résumé
    print("\n" + "="*60)
    print("🎉 COMPARAISON TERMINÉE AVEC SUCCÈS !")
    print("="*60)
    print("\n📊 Fichiers générés :")
    print("   • comparison_XMB.png - Comparaisons individuelles")
    print("   • tokenizer_comparison_complete.png - Comparaison globale")
    print("   • tokenizer_comparison_results.pkl - Résultats complets")
    print("   • model_BPE_XMB.pth - Modèles BPE entraînés")
    print("   • model_AGBPE_XMB.pth - Modèles AG-BPE entraînés")
    print("\n💡 Consultez les graphiques pour voir quel tokenizer est le plus performant !")

    return 0


if __name__ == "__main__":
    sys.exit(main())
