import sys

from EvaluateRAKE import main

if __name__ == "__main__":
    sys.argv[1:1] = [
        "--dataset",
        "open",
    ]  # passing the open dataset into the argparser in the main method
    main()
