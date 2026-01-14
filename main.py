import argparse
import sys

def main():
    """
    Main entry point for running the TP5 exercises.
    
    This script allows running each exercise independently using a
    command-line interface, similar to the TP3 project structure.
    """
    parser = argparse.ArgumentParser(
        description="Run exercises for TP5: Sequence Modeling and Attention Mechanisms.",
        formatter_class=argparse.RawTextHelpFormatter
    )
    
    parser.add_argument(
        "--exercise",
        required=True,
        choices=['1', '2', '3', 'theory'],
        help="""Specify the exercise to run:
  '1'     - Exercise 1: Basic Attention Layer (GRU + SimpleAttention).
  '2'     - Exercise 2: Sequence-to-Sequence with Cross-Attention.
  '3'     - Exercise 3: Improved TAP Architecture for long-term reconstruction.
  'theory'- Run the theoretical analysis of attention mechanisms."""
    )
    
    args = parser.parse_args()
    
    exercise = args.exercise
    
    if exercise == '1':
        try:
            from exercises.exercise_1_attention_layer import run_exercise_1
            run_exercise_1()
        except ImportError:
            print("Error: Could not import exercise 1. Make sure all dependencies are installed and files are in place.")
            sys.exit(1)
            
    elif exercise == '2':
        try:
            from exercises.exercise_2_seq2seq import run_exercise_2
            run_exercise_2()
        except ImportError:
            print("Error: Could not import exercise 2. Make sure all dependencies are installed and files are in place.")
            sys.exit(1)

    elif exercise == '3':
        try:
            from exercises.exercise_3_tap_improvement import run_exercise_3
            run_exercise_3()
        except ImportError:
            print("Error: Could not import exercise 3. Make sure all dependencies are installed and files are in place.")
            sys.exit(1)

    elif exercise == 'theory':
        try:
            from exercises.theoretical_analysis import analyze_scaled_attention
            analyze_scaled_attention()
        except ImportError:
            print("Error: Could not import theoretical analysis. Make sure all dependencies are installed and files are in place.")
            sys.exit(1)

if __name__ == "__main__":
    main()
