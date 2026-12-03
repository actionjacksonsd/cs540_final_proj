"""
Train an Instruction2Vec model to generate semantic vectors for assembly instructions.
Each instruction is decomposed into [opcode, operand_1, operand_2, ...], embedded
via Skip-gram Word2Vec, and concatenated into a fixed-length instruction vector.

Input:  Text file with one tokenized instruction sequence per line, where tokens
        within an instruction are delimited by '|' (e.g., "mov|eax|ebx add|eax|imm").
        If spaces separate raw instructions, customize `parse_instruction()`.
Output: Saved Word2Vec model and a pickle file containing `insn2vec`, `word2id`,
        `id2word`, and training metadata.
"""

import argparse
import os
import pickle
import re
import sys
import numpy as np
from gensim.models import Word2Vec


def parse_instruction(token, max_components=4):
    """
    Decompose a single instruction into [opcode, op1, op2, ...].
    Supports pipe-delimited tokens ("mov|eax|ebx") or raw assembly ("mov eax, ebx").
    Pads/truncates to `max_components` so every instruction vector has equal length.
    """
    if '|' in token:
        parts = [p.strip() for p in token.split('|') if p.strip()]
    else:
        parts = [p for p in re.split(r'[\s,]+', token.strip()) if p]

    # Pad missing operand slots with <PAD>
    parts = parts[:max_components]
    while len(parts) < max_components:
        parts.append('<PAD>')
    return parts


class InstructionCorpus:
    """Streams parsed instruction component sequences from disk."""

    def __init__(self, file_path, max_components=4):
        self.file_path = file_path
        self.max_components = max_components

    def __iter__(self):
        with open(self.file_path, 'r', encoding='utf-8') as f:
            for line in f:
                instructions = line.strip().split()
                if not instructions:
                    continue
                # Flatten instruction components in sequence order for context window training
                components = []
                for insn in instructions:
                    components.extend(parse_instruction(insn, self.max_components))
                yield components

    def iter_unique_instructions(self):
        """Yield unique raw instruction strings in the corpus."""
        seen = set()
        with open(self.file_path, 'r', encoding='utf-8') as f:
            for line in f:
                for insn in line.strip().split():
                    if insn not in seen:
                        seen.add(insn)
                        yield insn


class TrainInstruction2Vec:
    def __init__(self, args):
        self.config = args
        self.data_file_path = args['input_path']
        self.max_components = int(args['max_components'])
        self.component_dim = int(args['component_dim'])
        self.total_emb_dim = self.max_components * self.component_dim
        self.get_output_path(args)
        self.model = None

    def get_output_path(self, config):
        if not os.path.isdir(config['output_dir']):
            sys.exit(f"[ERROR] The output folder does not exist: {config['output_dir']}")

        cnt = 1
        self.output_path = os.path.join(config['output_dir'], f'insn2vec_{cnt}.emb')
        while os.path.exists(self.output_path):
            cnt += 1
            self.output_path = os.path.join(config['output_dir'], f'insn2vec_{cnt}.emb')

        self.model_folder = os.path.join(config['output_dir'], f'model_{cnt}')
        os.makedirs(self.model_folder, exist_ok=True)

    def train(self):
        corpus = InstructionCorpus(self.data_file_path, self.max_components)

        # Adjust window_size by max_components so context spans neighboring instructions
        effective_window = int(self.config['window_size']) * self.max_components

        self.model = Word2Vec(
            sentences=corpus,
            vector_size=self.component_dim,
            window=effective_window,
            min_count=int(self.config['min_count']),
            sg=1,  # 1 = Skip-gram (matches original TF skipgram op)
            negative=int(self.config['num_neg_samples']),
            sample=float(self.config['subsample']),
            alpha=float(self.config['learning_rate']),
            min_alpha=float(self.config['learning_rate']) * 0.0001,
            epochs=int(self.config['num_epochs']),
            workers=int(self.config['thread_num']),
            batch_words=int(self.config['batch_size']),
        )

        # Ensure <PAD> maps to a deterministic zero vector
        if '<PAD>' in self.model.wv:
            self.model.wv['<PAD>'] = np.zeros(self.component_dim, dtype=np.float32)

    def get_instruction_vector(self, raw_insn):
        """Concatenate component embeddings to form the full Instruction2Vec vector."""
        parts = parse_instruction(raw_insn, self.max_components)
        zero_vec = np.zeros(self.component_dim, dtype=np.float32)
        vectors = [
            self.model.wv[part] if (part != '<PAD>' and part in self.model.wv) else zero_vec
            for part in parts
        ]
        return np.concatenate(vectors, axis=0)

    def save(self):
        model_path = os.path.join(self.model_folder, 'instruction2vec.model')
        self.model.save(model_path)

        corpus = InstructionCorpus(self.data_file_path, self.max_components)
        insn2id = {}
        id2insn = []
        insn2vec = {}

        for idx, insn in enumerate(corpus.iter_unique_instructions()):
            insn2id[insn] = idx
            id2insn.append(insn)
            insn2vec[insn] = self.get_instruction_vector(insn)

        payload = {
            'vocab_size': len(id2insn),
            'component_vocab_size': len(self.model.wv),
            'max_components': self.max_components,
            'component_dim': self.component_dim,
            'embedding_size': self.total_emb_dim,
            'word2id': insn2id,
            'id2word': id2insn,
            'insn2vec': insn2vec,
            'num_epochs': int(self.config['num_epochs']),
            'learning_rate': float(self.config['learning_rate']),
            'num_neg_samples': int(self.config['num_neg_samples']),
            'batch_size': int(self.config['batch_size']),
            'window_size': int(self.config['window_size']),
            'min_count': int(self.config['min_count']),
            'subsample': float(self.config['subsample']),
        }

        with open(self.output_path, 'wb') as f:
            pickle.dump(payload, f)

        print(f"Saved Instruction2Vec model to {model_path}")
        print(f"Saved {len(insn2vec)} instruction vectors (dim={self.total_emb_dim}) to {self.output_path}")


def get_config():
    parser = argparse.ArgumentParser(description="Train Instruction2Vec embeddings.")
    parser.add_argument('-i', '--input_path', required=True, type=str, help='Input corpus file')
    parser.add_argument('-o', '--output_dir', default='embed_output', type=str, help='Output directory')
    parser.add_argument('-tn', '--thread_num', default=8, type=int, help='Number of worker threads')
    parser.add_argument('-mc_comp', '--max_components', default=4, type=int,
                        help='Max slots per instruction (1 opcode + N-1 operands)')
    parser.add_argument('-cd', '--component_dim', default=64, type=int,
                        help='Embedding dimension per component (total dim = max_components * component_dim)')
    parser.add_argument('-ne', '--num_epochs', default=100, type=int, help='Training epochs')
    parser.add_argument('-l', '--learning_rate', default=0.025, type=float, help='Initial learning rate')
    parser.add_argument('-nn', '--num_neg_samples', default=25, type=int, help='Negative samples')
    parser.add_argument('-b', '--batch_size', default=512, type=int, help='Batch size in words')
    parser.add_argument('-ws', '--window_size', default=5, type=int, help='Instruction context window size')
    parser.add_argument('-mc', '--min_count', default=1, type=int, help='Minimum component frequency')
    parser.add_argument('-s', '--subsample', default=0.01, type=float, help='Subsampling threshold')
    return vars(parser.parse_args())


def main():
    config = get_config()
    trainer = TrainInstruction2Vec(config)
    trainer.train()
    trainer.save()


if __name__ == '__main__':
    main()
