import os
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from tqdm import tqdm

def train_bpe_tokenizer(data_dir='data', vocab_size=18000, output_path='bpe_tokenizer_18k.json'):
    """
    Entraîne un tokenizer BPE standard avec un vocabulaire de 18 000 tokens
    pour être comparable au tokenizer AG-BPE.

    Args:
        data_dir: Répertoire contenant les fichiers .txt d'entraînement
        vocab_size: Taille du vocabulaire (18000 pour correspondre à AG-BPE)
        output_path: Chemin de sauvegarde du tokenizer
    """

    if os.path.exists(output_path):
        print(f"✅ Tokenizer BPE existant trouvé: {output_path}")
        return output_path

    print(f"\n{'='*60}")
    print(f"🔧 Entraînement du tokenizer BPE standard")
    print(f"{'='*60}")
    print(f"📊 Vocabulaire cible: {vocab_size} tokens")

    # Créer le tokenizer BPE
    tokenizer = Tokenizer(BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = Whitespace()

    # Configurer l'entraîneur avec les mêmes special tokens que AG-BPE
    # AG-BPE utilise: <pad>, <unk>, <bos>, <eos>
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["<pad>", "<unk>", "<bos>", "<eos>"],
        show_progress=True,
        min_frequency=2  # Même fréquence minimale que AG-BPE
    )

    # Récupérer tous les fichiers .txt
    files = [os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith('.txt')]

    if not files:
        raise ValueError(f"❌ Aucun fichier .txt trouvé dans {data_dir}")

    print(f"📂 Nombre de fichiers d'entraînement: {len(files)}")

    # Entraîner le tokenizer
    print("🔄 Entraînement en cours...")
    tokenizer.train(files, trainer)

    # Configurer le post-processing
    # Utilisation de <bos> et <eos> comme dans AG-BPE
    tokenizer.post_processor = TemplateProcessing(
        single="<bos> $A <eos>",
        pair="<bos> $A <eos> $B:1 <eos>:1",
        special_tokens=[("<bos>", 2), ("<eos>", 3)]
    )

    # Sauvegarder le tokenizer
    tokenizer.save(output_path)

    # Afficher les informations
    vocab = tokenizer.get_vocab()
    print(f"\n✅ Tokenizer BPE entraîné avec succès!")
    print(f"📊 Taille du vocabulaire: {len(vocab)} tokens")
    print(f"💾 Sauvegardé: {output_path}")

    # Afficher quelques exemples de tokens
    print("\n📝 Exemples de tokens:")
    sample_tokens = list(vocab.items())[:10]
    for token, idx in sample_tokens:
        print(f"   {repr(token)}: {idx}")

    return output_path


def main():
    """Point d'entrée principal pour entraîner le tokenizer BPE"""

    data_dir = 'data'

    if not os.path.exists(data_dir):
        print(f"❌ Erreur: Le répertoire '{data_dir}' n'existe pas!")
        print(f"   Créez un répertoire 'data' avec vos fichiers .txt")
        return

    # Entraîner le tokenizer BPE avec 18 000 tokens
    tokenizer_path = train_bpe_tokenizer(
        data_dir=data_dir,
        vocab_size=18000,
        output_path='bpe_tokenizer_18k.json'
    )

    print("\n" + "="*60)
    print("🎉 Entraînement terminé!")
    print("="*60)
    print(f"📁 Tokenizer BPE: {tokenizer_path}")
    print(f"📁 Tokenizer AG-BPE: ag_bpe_tokenizer_v4.json")
    print("\n💡 Vous pouvez maintenant comparer les deux tokenizers avec:")
    print("   python compare_tokenizers.py")


if __name__ == "__main__":
    main()
