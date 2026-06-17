def create_dataset(sequence, seq_length=10):
    inputs = []
    targets = []

    for i in range(len(sequence) - seq_length):
        input_seq = sequence[i:i+seq_length]
        target_seq = sequence[i+1:i+seq_length+1]

        inputs.append(input_seq)
        targets.append(target_seq)

    return inputs, targets


def load_sequence(file_path):
    with open(file_path, "r") as file:
        return file.read().strip()


if __name__ == "__main__":
    file_path = "../data/cleaned_dna.txt"

    dna_sequence = load_sequence(file_path)

    inputs, targets = create_dataset(dna_sequence, seq_length=10)

    print("Total samples:", len(inputs))
    print("Example input:", inputs[0])
    print("Example target:", targets[0])