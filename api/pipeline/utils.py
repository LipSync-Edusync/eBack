import os

def find_file(directory: str, filename: str) -> bool:
    """
    Searches recursively inside `directory`
    Returns True if filename is found, else False
    """

    for root, dirs, files in os.walk(directory):
        if filename in files:
            print(f"[[==>{os.path.join(root, filename)}<=== ]]")
            return True

    return False
