'''
train the embedding model in order to get the vectors representing each instructions
the vectors embed the semantic information of instruction inside

the input: the output of prep_embed_input (output_path)
the output: the embedding model and mapping between the integer to vectors
'''

import os
import sys
import argparse
import tensorflow as tf
import numpy as np
import pickle
import time
from six.moves import xrange

# Tensorflow compatibility layer
if hasattr(tf, 'compact') and hasattr(tf.compat, 'v1'):
    tf.compat.v1.disable_eager_execution()

class Options(object):
    def __init__(self):
        pass


class TrainEmbed(object):
    def __init__(self, args, session):
        self._session = session
        self._word2id = {}
        self._id2word = []
        self.global_epoch = 0
        self.num_threads = int(args['thread_num'])
        self.data_file_path = args['input_path']
        self.read_config(args)
        self.get_output_path(args)
        self.load_vocab_and_build_graph()

    def read_config(self, config):
        self._options = Options()
        self._options.train_data = config.get('input_path', 'embed_input')
        self._options.emb_dim = int(config.get('embedding_size', config.get('embed_dim', 256)))
        self._options.batch_size = int(config.get('batch_size', 512))
        self._options.window_size = int(config.get('window_size', 5))
        self._options.min_count = int(config.get('min_count', 1))
        self._options.subsample = float(config.get('subsample', 0.01))
        self._options.epochs_to_train = int(config.get('num_epochs', 10))
        self._options.learning_rate = float(config.get('learning_rate', 0.01))
        self._options.num_samples = int(config.get('num_neg_samples', 5))

    def get_output_path(self, config):
        if os.path.isdir(config['output_dir']):
            cnt = 1
            self.output_path = os.path.join(config['output_dir'], 'embed_%d.emb' % cnt)
            while(os.path.exists(self.output_path)):
                cnt += 1
                self.output_path = os.path.join(config['output_dir'], 'embed_%d.emb' % cnt)
            self.model_folder = os.path.join(config['output_dir'], 'model_%d' % cnt)
            os.mkdir(self.model_folder)
        else:
            error_str = '[ERROR] the output folder does not exist! ... %s' % config['output_dir']
            sys.exit(error_str)

    def load_vocab_and_build_graph(self):
        opts = self._options

        print("[TrainEmbed] Reading training corpus from:", opts.train_data)
        words_list = []
        with open(opts.train_data, 'r', encoding='utf-8') as f:
            for line in f:
                words_list.extend(line.strip().split())

        if not words_list:
            raise ValueError("[ERROR] Training data file is empty!")

        # Build vocabulary counts
        from collections import Counter
        word_counts = Counter(words_list)
        
        # Filter by min_count
        valid_words = [w for w, c in word_counts.items() if c >= opts.min_count]
        valid_words.sort(key=lambda w: word_counts[w], reverse=True)
        
        self._id2word = ['<UNK>'] + valid_words
        self._word2id = {w: i for i, w in enumerate(self._id2word)}
        opts.vocab_size = len(self._id2word)
        opts.vocab_counts = np.array([word_counts.get(w, 0) for w in self._id2word], dtype=np.int32)
        opts.words_per_epoch = len(words_list)

        print("Vocab size: ", opts.vocab_size - 1, " + UNK")
        print("Words per epoch: ", opts.words_per_epoch)

        # Generate simple skip-gram training pairs from corpus
        print("[TrainEmbed] Generating skip-gram pairs...")
        numeric_tokens = [self._word2id.get(w, 0) for w in words_list]
        
        all_train_examples = []
        all_train_labels = []
        
        for idx, target in enumerate(numeric_tokens):
            start = max(0, idx - opts.window_size)
            end = min(len(numeric_tokens), idx + opts.window_size + 1)
            for other_idx in range(start, end):
                if other_idx != idx:
                    all_train_examples.append(target)
                    all_train_labels.append([numeric_tokens[other_idx]])

        all_train_examples = np.array(all_train_examples, dtype=np.int32)
        all_train_labels = np.array(all_train_labels, dtype=np.int32)

        # Setup TF placeholders & variables
        self.train_dataset = tf.placeholder(tf.int32, shape=[None])
        self.train_labels = tf.placeholder(tf.int32, shape=[None, 1])

        w_in = tf.Variable(
            tf.random_uniform([opts.vocab_size, opts.emb_dim], -0.5 / opts.emb_dim, 0.5 / opts.emb_dim),
            name="w_in")
        w_out = tf.Variable(tf.zeros([opts.vocab_size, opts.emb_dim]), name="w_out")

        nce_weights = w_out
        nce_biases = tf.Variable(tf.zeros([opts.vocab_size]), name="nce_biases")

        # NCE Loss for Word2Vec training
        loss = tf.reduce_mean(
            tf.nn.nce_loss(
                weights=nce_weights,
                biases=nce_biases,
                labels=self.train_labels,
                inputs=tf.nn.embedding_lookup(w_in, self.train_dataset),
                num_sampled=opts.num_samples,
                num_classes=opts.vocab_size
            )
        )

        global_step = tf.Variable(0, name="global_step")
        optimizer = tf.train.AdamOptimizer(learning_rate=opts.learning_rate).minimize(loss, global_step=global_step)

        self._w_in = w_in
        self._loss = loss
        self._train = optimizer
        self.step = global_step
        self._epoch = tf.Variable(0, name="current_epoch")
        self._words = tf.Variable(0, name="total_words")
        
        inc_epoch = self._epoch.assign_add(1)
        inc_words = self._words.assign_add(len(all_train_examples))
        self.epoch_update_op = tf.group(inc_epoch, inc_words)

        self.examples_np = all_train_examples
        self.labels_np = all_train_labels

        tf.global_variables_initializer().run()
        self.saver = tf.train.Saver(max_to_keep=100)

    def train(self):
        opts = self._options
        batch_size = opts.batch_size
        num_examples = len(self.examples_np)
        
        indices = np.arange(num_examples)
        np.random.shuffle(indices)

        total_loss = 0.0
        batches = 0
        for start_idx in range(0, num_examples, batch_size):
            end_idx = min(start_idx + batch_size, num_examples)
            batch_indices = indices[start_idx:end_idx]
            
            batch_x = self.examples_np[batch_indices]
            batch_y = self.labels_np[batch_indices]

            _, loss_val, step_val = self._session.run(
                [self._train, self._loss, self.step],
                feed_dict={self.train_dataset: batch_x, self.train_labels: batch_y}
            )
            total_loss += loss_val
            batches += 1

        self._session.run(self.epoch_update_op)
        epoch, step = self._session.run([self._epoch, self.step])
        self.global_epoch = epoch
        print(f"Epoch {epoch:4d} Step {step:8d}: Average Loss = {total_loss / max(1, batches):12.6f}")
        sys.stdout.flush()

    def save(self):
        ckpt_name = os.path.join(self.model_folder, 'model_%d.ckpt' % self.global_epoch)
        self.saver.save(self._session, ckpt_name)

        insn_embed = {}
        insn_embed['vocab_size'] = self._options.vocab_size
        insn_embed['embedding_size'] = self._options.emb_dim
        insn_embed['word2id'] = self._word2id
        insn_embed['id2word'] = self._id2word
        insn_embed['num_epochs'] = self._options.epochs_to_train
        insn_embed['learning_rate'] = self._options.learning_rate
        insn_embed['num_neg_samples'] = self._options.num_samples
        insn_embed['batch_size'] = self._options.batch_size
        insn_embed['window_size'] = self._options.window_size
        insn_embed['min_count'] = self._options.min_count
        insn_embed['subsample'] = self._options.subsample

        if os.path.exists(self.output_path):
            os.remove(self.output_path)
            
        pickle.dump(insn_embed, open(self.output_path, 'wb'))
        print('Saved word embedding network as %s.' % self.output_path)


def get_config():
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', '--input_path', dest='input_path', help='The input file for training embedding model', type=str, required=True)
    parser.add_argument('-o', '--output_dir', dest='output_dir', help='The output folder saving the trained embedding information', type=str, required=False, default='embed_output')
    parser.add_argument('-tn', '--thread_num', dest='thread_num', help='Number of threads', type=int, required=False, default=40)
    parser.add_argument('-sw', '--save_window', dest='save_window', help='Saving the trained information every save_window epoch', type=int, required=False, default=5)
    parser.add_argument('-e', '--embed_dim', dest='embed_dim', help='Dimension of the embedding vector for each instruction', type=int, required=False, default=256)
    parser.add_argument('-ne', '--num_epochs', dest='num_epochs', help='Number of epochs for training the embedding model', type=int, required=False, default=10)
    parser.add_argument('-l', '--learning_rate', dest='learning_rate', help='Learning rate', type=float, required=False, default=0.01)
    parser.add_argument('-nn', '--num_neg_samples', dest='num_neg_samples', help='Number of negative samples', type=int, required=False, default=5)
    parser.add_argument('-b', '--batch_size', dest='batch_size', help='Batch size', type=int, required=False, default=512)
    parser.add_argument('-ws', '--window_size', dest='window_size', help='Window size', type=int, required=False, default=5)
    parser.add_argument('-mc', '--min_count', dest='min_count', help='Ignoring all words with total frequency lower than this', type=int, required=False, default=1)
    parser.add_argument('-s', '--subsample', dest='subsample', help='Subsampling threshold', type=float, required=False, default=0.01)

    args = parser.parse_args()
    return {
        'input_path': args.input_path,
        'output_dir': args.output_dir,
        'thread_num': args.thread_num,
        'save_window': args.save_window,
        'embed_dim': args.embed_dim,
        'num_epochs': args.num_epochs,
        'learning_rate': args.learning_rate,
        'num_neg_samples': args.num_neg_samples,
        'batch_size': args.batch_size,
        'window_size': args.window_size,
        'min_count': args.min_count,
        'subsample': args.subsample
    }


def main():
    config_info = get_config()

    tf_v1 = tf.compat.v1 if hasattr(tf, 'compat') else tf
    
    with tf_v1.Graph().as_default(), tf_v1.Session() as session:
           with tf.device("/cpu:0"):
            my_embed = TrainEmbed(config_info, session)
            for _ in xrange(my_embed._options.epochs_to_train):
                my_embed.train()
                if my_embed.global_epoch % int(config_info['save_window']) == 0:
                    my_embed.save()
            my_embed.save()


if __name__ == '__main__':
    main()
