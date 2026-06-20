'''
Predicting Rainfall using KNN
6/20/2026

John Nico T. De Castro

A program that predicts rainfall using the K-Nearest Neighbors algorithm with Minkowski distance as the distance metric.

Observations:
* MODIFYING DATASET_SPLIT
- With k=5, p=2, a training-test dataset split of [0.3, 0.7] had one of the highest computed accuracy at 96.9714%
    - [0.25, 0.75] = 96.2667%
    - [0.35, 0.65] = 96.9231%

* USING OTHER VALUES OF K
- 70/30 (Train/Test), k=1, p=2, accuracy = 95.4667%
- 70/30 (Train/Test), k=5, p=2, accuracy = 96.0%
- 70/30 (Train/Test), k=7, p=2, accuracy = 96.4%
- 70/30 (Train/Test), k=11, p=2, accuracy = 96.2667%
- 70/30 (Train/Test), k=[12-14], p=2, accuracy = 96.6667%     ** IDEAL k = [12-14]
- 70/30 (Train/Test), k=15, p=2, accuracy = 96.1333%

* USING OTHER VALUES OF P
- 70/30 (Train/Test), k=5, p=1, accuracy = 88.9333%
- 70/30 (Train/Test), k=5, p=2, accuracy = 96.0%
- 70/30 (Train/Test), k=5, p=4, accuracy = 96.7333%
- 70/30 (Train/Test), k=5, p=6, accuracy = 95.6%
- 70/30 (Train/Test), k=5, p=10, accuracy = 94.9333%
- 70/30 (Train/Test), k=5, p=20, accuracy = 95.2%
- Odd p values resulted in lower accuracy, usually around 88-89%

* REMOVED PRESSURE VARIABLE
- Resulted in 98% accuracy
'''

DATASET_FILENAME = "weather_forecast_data.csv"
OUTPUT_FILENAME = "output.txt"
DATASET_SPLIT = [0.7, 0.3]    # [training, test]


def main():
    if not is_valid_split():
        return 1

    if not is_dataset_file_existing():
        return 1

    dataset_size, training_set, test_set, test_set_correct_classifications, features = read_dataset()

    k = ask_int_input("Enter k (nearest-neighbor) value: ")
    p = ask_int_input("Enter p (minkowski distance) value: ")

    metadata = [dataset_size, len(training_set), len(test_set), k, p]

    test_set_classifications = [-1 for _ in range(len(test_set))]

    # compute classifications
    test_set_classifications = perform_k_nearest_neighbor(training_set, test_set, test_set_classifications, k, p)

    # compute accuracy given test_set and test_set_correct_classification
    accuracy = compute_accuracy(test_set_classifications, test_set_correct_classifications)

    generate_output(metadata, features, test_set, test_set_classifications, accuracy)

    return 0


def is_valid_split():
    if DATASET_SPLIT[0] + DATASET_SPLIT[1] != 1:
        print("Error: Invalid dataset split, sum must equal to 1")
        return False
    return True


def is_dataset_file_existing():
    file = None
    try:
        file = open(DATASET_FILENAME, 'r')
    except FileNotFoundError:
        print("Error: Dataset file not found")
    return file


def read_dataset():
    print("Reading dataset...")

    training_set, test_set, test_set_correct_classification = [], [], []

    dataset_size = get_dataset_size()
    dataset_file = open(DATASET_FILENAME, 'r')
    features = dataset_file.readline().strip().split(',')

    for line in dataset_file:
        line = line.split(',')
        classification = line.pop().strip()     # remove classification temporarily
        if len(training_set) != round(dataset_size*DATASET_SPLIT[0]):   # build training_set first
            data = [float(str_data) for str_data in line]       # add features
            data.append(classification)     # append classification to end of data
            training_set.append(data)
        else:       # build test set
            test_set_correct_classification.append(classification)
            data = [float(str_data) for str_data in line]
            data.append(classification)
            test_set.append(data)

    print("Done reading dataset...")
    return dataset_size, training_set, test_set, test_set_correct_classification, features


def ask_int_input(prompt):
    while True:
        str_input = input(prompt)
        if str_input.isdigit():
            return int(str_input)
        print("\nPlease enter an integer value.\n")


def get_dataset_size():
    with open(DATASET_FILENAME, 'r') as dataset:
        lines = dataset.readlines()
        dataset_size = len(lines) - 1   # -1 for column headers
        return dataset_size


def perform_k_nearest_neighbor(training_set, test_set, test_set_classifications, k, p):
    # Pseudocode
    # Iterate over test_set
    # for each index, feature_vector:
    #   compute all distance bet. feature_vector and each feature_vector in training set
    #   sort & save classifications of k nearest neighbors
    #   count both binary classifications
    #   get max(counts), set as test_set_classification[index]
    print("Starting k-nearest neighbor...")
    for vect_index, feature_vector in enumerate(test_set):
        print(f"Performing k-nearest neighbor (Test Case: {vect_index+1}/{len(test_set)})")

        distances = []  # format is [distance, index]

        # NOTE: The alternative method was used in getting the k-nearest neighbors, compute all distances, sort, and get k nearest

        # compute distances
        for index in range(len(training_set)):
            distances.append([sum([(feature_vector[var_index] - training_set[index][var_index])**p for var_index in range(len(feature_vector)-1)])**(1/p), training_set[index][-1]])

        # sort
        try:
            distances = sorted(distances, key=lambda e:e[0])
        except TypeError:       # for odd p values that introduce complex numbers
            distances = sorted(distances, key=lambda e:e[0].imag)

        # get classifications of k-nearest neighbors
        k_classifications = [pair[1] for pair in distances[0:k]]

        # count classifications
        classifications_dict = {}
        for classification in k_classifications:
            if classification not in classifications_dict:
                classifications_dict[classification] = 1
            else:
                classifications_dict[classification] += 1

        # FOR TESTING PURPOSES!
        # print(distances)
        # print(f"Test Index: {vect_index+1751}   Classification Counts: {classifications_dict}")

        # set classification with highest as the test_set_classification[index_of_current_test_feature_vector]
        test_set_classifications[vect_index] = max(classifications_dict, key=classifications_dict.get)

    print("Finished classifying test set!\n")
    return test_set_classifications


def compute_accuracy(test_set_classifications, test_set_correct_classifications):
    print("Computing accuracy...")
    total_classifications = len(test_set_classifications)
    correct_classifications = 0

    for index in range(total_classifications):
        if test_set_classifications[index] == test_set_correct_classifications[index]:
            correct_classifications += 1
    
    accuracy = correct_classifications / total_classifications * 100
    print(f"Computed accuracy: {round(accuracy,4)}%\n")
    return accuracy


def generate_output(metadata, features, test_set, test_set_classifications, accuracy):
    print("Writing output file...")

    output_file = open(OUTPUT_FILENAME, 'w')

    # Add header text
    output_file.write('K-Nearest Neighbors for Weather Forecast Data\n')
    output_file.write('JNTDeCastro, 2022-12523\n\n')

    # Add metadata
    output_file.write(f'Dataset size: {metadata[0]}\n')
    output_file.write(f'Train size: {metadata[1]} ({DATASET_SPLIT[0]*100}%)\n')
    output_file.write(f'Test size: {metadata[2]} ({DATASET_SPLIT[1]*100}%)\n')
    output_file.write(f'k={metadata[3]}, p={metadata[4]}\n\n')

    # Add column headers
    output_file.write('Test Index\t[')
    for i, feature in enumerate(features):
        if i+1 == len(features):        # if adding last header
            output_file.write(f"-> {feature}\n\n")
        elif i+1 == len(features) - 1:  # if adding last feature
            output_file.write(f"'{feature}']\t")
        else:                           # adding first to 2nd to last feature
            output_file.write(f"'{feature}', ")

    # Add data rows & accuracy
    test_index = metadata[1] + 1
    for row in range(len(test_set)):
        output_file.write(f'{test_index}\t')
        output_file.write(f'{test_set[row][:-1]} ')
        output_file.write(f'\t-> {test_set_classifications[row]}\n')
        test_index += 1
    output_file.write("-------------------------------------------------\n")
    output_file.write(f"ACCURACY: {round(accuracy, 4)}%\n\n")

    print(f"Successfully created {OUTPUT_FILENAME}")


if __name__=="__main__":
    main()