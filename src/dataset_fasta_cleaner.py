def clean_fasta(file_path):
    sequence = ""

    with open(file_path, "r") as file:
        for line in file:
            if line.startswith(">"):
                continue
            sequence += line.strip()

    return sequence.upper()


def filter_dna(seq):
    valid_chars = {'A', 'T', 'G', 'C'}
    return "".join([c for c in seq if c in valid_chars])


def save_cleaned_sequence(seq, output_path):
    with open(output_path, "w") as file:
        file.write(seq)


if __name__ == "__main__":
    # 👇 Correct relative path from src/ folder
    input_path = "../data/sequence.fasta"
    output_path = "../data/cleaned_dna.txt"

    dna_sequence = clean_fasta(input_path)
    dna_sequence = filter_dna(dna_sequence)

    save_cleaned_sequence(dna_sequence, output_path)

    print("Final Length:", len(dna_sequence))
    print("First 100 chars:", dna_sequence[:100])
    print("Unique characters:", set(dna_sequence))