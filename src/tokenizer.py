def create_vocab():
    vocab = {
        'A': 0,
        'T': 1,
        'G': 2,
        'C': 3
    }
    return vocab


def encode(sequence, vocab):
    return [vocab[char] for char in sequence]


def decode(encoded_seq, reverse_vocab):
    return "".join([reverse_vocab[num] for num in encoded_seq])


if __name__ == "__main__":
    from create_dataset import load_sequence, create_dataset

    dna_sequence = load_sequence("../data/cleaned_dna.txt")

    inputs, targets = create_dataset(dna_sequence, seq_length=10)

    vocab = create_vocab()
    reverse_vocab = {v: k for k, v in vocab.items()}

    # Encode first sample
    encoded_input = encode(inputs[0], vocab)
    encoded_target = encode(targets[0], vocab)

    print("Input:", inputs[0])
    print("Encoded Input:", encoded_input)

    print("Target:", targets[0])
    print("Encoded Target:", encoded_target)

    # Decode check
    print("Decoded back:", decode(encoded_input, reverse_vocab))