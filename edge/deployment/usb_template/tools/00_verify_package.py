"""Standard-library-only integrity check; does not open camera or send messages."""
from common import check_files

if __name__ == "__main__":
    check_files()
    print("PASS: delivered files, candidate weight and local-only configuration verified.")
