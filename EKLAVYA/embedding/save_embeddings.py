#!/usr/bin/env python3

import argparse
import os
import pickle
import sys

# Using TensorFlow v1 compatibility mode for legacy graph/session logic
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()

embeddings = {}


def get_config():
    parser = argparse.ArgumentParser()
    parser.add_argument('-p', '--embed_pickle_path', dest='embed_pickle_path', help='The file saving all training parameters', type=str, required=True)
    parser.add_argument('-i', '--int2insn_map_path', dest='int2insn_path', help='The pickle file saving int -> instruction mapping.', type=str, required=False, default='int2insn.map')
    parser.add_argument('-m', '--model_path', dest='model_path', help='The file saving the trained embedding model', type=str, required=True)
    parser.add_argument('-o', '--output_file', dest='output_file', help='The file saving the embedding vector for each instruction', type=str, required=False, default='embed.pkl')

    args = parser.parse_args()

    config_info = {
        'embed_pickle_path': args.embed_pickle_path,
        'model_path': args.model_path,
        'output_file': args.output_file,
        'int2insn_path': args.int2insn_path
    }

    return config_info


def main():
    config_info = get_config()

    embed_pickle_path = config_info['embed_pickle_path']
    model_path = config_info['model_path']
    output_file = config_info['output_file']
    int2insn_path = config_info['int2insn_path']

    with tf.Graph().as_default(), tf.Session() as sess:
        print("Loading model...")
        saver = tf.train.import_meta_graph(model_path + ".meta")
        saver.restore(sess, model_path)
        print("Model loaded")

        print("Loading embed input data...")
        with open(embed_pickle_path, 'rb') as f:
            input_data = pickle.load(f, encoding='latin1')
        print("Embed input data loaded")

        print("Loading int to instruction map...")
        with open(int2insn_path, 'rb') as f:
            int2insn_map = pickle.load(f, encoding='latin1')
        int2insn_map['UNK'] = 'UNK'
        print("Int to instruction map loaded")

        w_out = [v for v in tf.global_variables() if v.name == "w_out:0"][0]

        num = 0
        total_num = len(input_data['word2id'])

        ids = []
        error_num = 0

        for word in input_data['word2id']:
            word_id = input_data['word2id'][word]
            ids.append(word_id)

            if len(ids) == 1000:
                part_vector = tf.nn.embedding_lookup(w_out, ids).eval()

                for i in range(len(ids)):
                    current_word_id = ids[i]
                    current_word = input_data['id2word'][current_word_id]
                    if current_word != 'UNK':
                        current_word = int(current_word)

                    vector = part_vector[i]
                    insn = int2insn_map[current_word]
                    embeddings[str(insn)] = {'vector': vector}

                ids = []
                num += 1000
                if num % 1000 == 0:
                    print(f"{num} computed ({100.0 * num / total_num:.2f}%)")

        if len(ids) > 0:
            part_vector = tf.nn.embedding_lookup(w_out, ids).eval()
            for i in range(len(ids)):
                current_word_id = ids[i]
                current_word = input_data['id2word'][current_word_id]
                if current_word != 'UNK':
                    current_word = int(current_word)

                vector = part_vector[i]
                insn = int2insn_map[current_word]
                embeddings[str(insn)] = {'vector': vector}

        print(f"{error_num} Errors")
        with open(output_file, "wb") as f:
            pickle.dump(embeddings, f)
        print("Done")


if __name__ == '__main__':
    main()
