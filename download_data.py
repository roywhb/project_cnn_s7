"""
Download the Fruits-360 dataset (100x100 version) into data/fruits-360/.

Usage (from the project folder):
    python download_data.py

Result (all fruits and varieties of the dataset, one folder per variety):
    data/fruits-360/Training/<variety folders>/*.jpg     e.g. Training/Apple Golden 1/
    data/fruits-360/Test/<variety folders>/*.jpg

How it works:
    The Kaggle archive is a single 9.6 GB zip that contains several versions of the
    dataset (original size, 100x100, ...). We only need the 100x100 Training and Test
    folders (~830 MB). A zip file has a "table of contents" at its end that says where
    each file is stored inside the archive. So we:
      1. read that table of contents (a few MB),
      2. download only the part of the archive that contains the files we need,
      3. extract those files,
      4. fix one folder whose name is spelled differently in Training and Test.

    If the download is interrupted, run the script again: it resumes where it stopped.

Only uses the Python standard library: nothing to install.
"""

import io
import os
import shutil
import sys
import time
import urllib.request
import zipfile

KAGGLE_URL = "https://www.kaggle.com/api/v1/datasets/download/moltean/fruits"

# Inside the archive, the folders we want start with this prefix
ARCHIVE_PREFIX = "fruits-360_100x100/fruits-360/"
WANTED_FOLDERS = ["Training/", "Test/"]

# Where things go on disk
DATA_DIR = "data"
OUTPUT_DIR = os.path.join(DATA_DIR, "fruits-360")
PARTIAL_FILE = os.path.join(DATA_DIR, "fruits-360_100x100.part")   # temporary, deleted at the end


# ---------------------------------------------------------------------------
# Small helpers to display progress
# ---------------------------------------------------------------------------

def format_time(seconds):
    seconds = int(seconds)
    if seconds >= 3600:
        return f"{seconds // 3600}h{(seconds % 3600) // 60:02d}m"
    return f"{seconds // 60}m{seconds % 60:02d}s"


def print_progress(label, done, total, start_time, unit="MB", done_at_start=0):
    """Print a progress bar on a single line, e.g.
    Downloading [########------------]  40.0%  332.1 / 830.2 MB  5.2 MB/s  1m35s left
    """
    fraction = done / total if total else 1
    bar_width = 30
    filled = int(bar_width * fraction)
    bar = "#" * filled + "-" * (bar_width - filled)

    elapsed = time.time() - start_time
    speed = (done - done_at_start) / elapsed if elapsed > 0 else 0   # units per second (this run only)
    time_left = (total - done) / speed if speed > 0 else 0

    if unit == "MB":
        amount = f"{done / 1e6:7.1f} / {total / 1e6:.1f} MB  {speed / 1e6:5.1f} MB/s"
    else:
        amount = f"{done:7d} / {total} {unit}  {speed:6.0f} {unit}/s"

    sys.stdout.write(f"\r{label} [{bar}] {fraction:6.1%}  {amount}  {format_time(time_left)} left ")
    sys.stdout.flush()


# ---------------------------------------------------------------------------
# A "file" that reads the archive directly from the internet
# ---------------------------------------------------------------------------

class RemoteZip(io.RawIOBase):
    """Behaves like an open file, but each read() asks the server for just those bytes
    (HTTP "Range" requests). Python's zipfile module can then read the zip's table of
    contents without downloading the whole archive.

    Once a part of the archive has been downloaded to disk (see `use_local_copy`),
    reads that fall into that part come from the disk instead of the internet.
    """

    def __init__(self, url):
        # Kaggle redirects to the real storage URL: resolve it once
        request = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(request) as response:
            self.url = response.geturl()
            # Header looks like "bytes 0-0/9579752889": the total size is after the "/"
            self.size = int(response.headers["Content-Range"].split("/")[1])
        self.position = 0
        self.local_file = None
        self.local_start = self.local_end = 0

    def use_local_copy(self, path, start, end):
        self.local_file = open(path, "rb")
        self.local_start, self.local_end = start, end

    # --- methods that make this object usable as a file ---
    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.position = offset
        elif whence == io.SEEK_CUR:
            self.position += offset
        else:  # io.SEEK_END
            self.position = self.size + offset
        return self.position

    def readinto(self, buffer):
        if self.position >= self.size:
            return 0

        # Is this position inside the part we already downloaded?
        if self.local_file and self.local_start <= self.position < self.local_end:
            n = min(len(buffer), self.local_end - self.position)
            self.local_file.seek(self.position - self.local_start)
            data = self.local_file.read(n)
        else:
            last_byte = min(self.position + len(buffer), self.size) - 1
            request = urllib.request.Request(self.url, headers={"Range": f"bytes={self.position}-{last_byte}"})
            with urllib.request.urlopen(request) as response:
                data = response.read()

        buffer[:len(data)] = data
        self.position += len(data)
        return len(data)


# ---------------------------------------------------------------------------
# The three steps
# ---------------------------------------------------------------------------

def find_wanted_files(archive):
    """Step 1: list the files we want, and the byte range of the archive that contains them."""
    all_files = archive.infolist()
    wanted_prefixes = [ARCHIVE_PREFIX + folder for folder in WANTED_FOLDERS]
    wanted = [f for f in all_files
              if f.filename.startswith(tuple(wanted_prefixes)) and not f.is_dir()]
    if not wanted:
        sys.exit("Could not find the 100x100 Training/Test folders in the archive "
                 "(the dataset layout on Kaggle may have changed).")

    # Files are stored one after the other. Our range starts at the first wanted file
    # and ends where the next (unwanted) file starts.
    start = min(f.header_offset for f in wanted)
    last_wanted = max(f.header_offset for f in wanted)
    later_offsets = [f.header_offset for f in all_files if f.header_offset > last_wanted]
    end = min(later_offsets) if later_offsets else archive.start_dir
    return wanted, start, end


def download_range(url, start, end):
    """Step 2: download bytes [start, end) of the archive to PARTIAL_FILE, with resume."""
    total = end - start
    already_downloaded = os.path.getsize(PARTIAL_FILE) if os.path.exists(PARTIAL_FILE) else 0

    if already_downloaded >= total:
        print("Archive part already downloaded.")
        return
    if already_downloaded:
        print(f"Resuming download ({already_downloaded / 1e6:.1f} MB already done).")

    request = urllib.request.Request(url, headers={"Range": f"bytes={start + already_downloaded}-{end - 1}"})
    start_time = time.time()
    done = already_downloaded
    last_print = 0

    with urllib.request.urlopen(request) as response, open(PARTIAL_FILE, "ab") as out:
        while True:
            chunk = response.read(1024 * 1024)   # 1 MB at a time
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if time.time() - last_print > 0.5 or done == total:   # refresh twice per second
                print_progress("Downloading", done, total, start_time, done_at_start=already_downloaded)
                last_print = time.time()
    print()

    if done != total:
        sys.exit("Download stopped before the end. Run the script again to resume.")


def extract(archive, wanted):
    """Step 3: write every wanted file to data/fruits-360/..."""
    start_time = time.time()
    for i, info in enumerate(wanted, start=1):
        relative_path = info.filename[len(ARCHIVE_PREFIX):]          # e.g. "Training/Banana 1/r_0_100.jpg"
        destination = os.path.join(OUTPUT_DIR, relative_path)
        os.makedirs(os.path.dirname(destination), exist_ok=True)
        with archive.open(info) as source, open(destination, "wb") as out:
            shutil.copyfileobj(source, out)
        if i % 500 == 0 or i == len(wanted):
            print_progress("Extracting ", i, len(wanted), start_time, unit="files")
    print()


def fix_folder_names():
    """Step 4: make Test folder names match Training folder names.

    Each folder is a class, so its name must be identical in Training and Test.
    The dataset has one inconsistency: "BlackBerry 4" in Training but "Blackberry 4" in Test.
    We rename the Test folder to the Training spelling (only if they differ by upper/lower case).
    """
    train_dir = os.path.join(OUTPUT_DIR, "Training")
    test_dir = os.path.join(OUTPUT_DIR, "Test")
    train_names = {name.lower(): name for name in os.listdir(train_dir)}

    for test_name in os.listdir(test_dir):
        train_name = train_names.get(test_name.lower())
        if train_name is not None and train_name != test_name:
            os.rename(os.path.join(test_dir, test_name), os.path.join(test_dir, train_name))
            print(f'Renamed Test folder "{test_name}" -> "{train_name}" to match Training.')


def main():
    if os.path.isdir(os.path.join(OUTPUT_DIR, "Training")) and os.path.isdir(os.path.join(OUTPUT_DIR, "Test")):
        print(f"{OUTPUT_DIR}/Training and Test already exist, nothing to download. "
              f"(Delete {OUTPUT_DIR} to download again.)")
        fix_folder_names()
        return

    os.makedirs(DATA_DIR, exist_ok=True)

    print("Reading the archive's table of contents (can take a minute)...")
    remote = RemoteZip(KAGGLE_URL)
    archive = zipfile.ZipFile(io.BufferedReader(remote, buffer_size=1024 * 1024))
    wanted, start, end = find_wanted_files(archive)
    print(f"Need {len(wanted)} images, {(end - start) / 1e6:.0f} MB to download "
          f"(instead of {remote.size / 1e9:.1f} GB for the full archive).")

    free_space = shutil.disk_usage(DATA_DIR).free
    if free_space < 2.5 * (end - start):   # the download + the extracted files, with some margin
        sys.exit(f"Not enough disk space: {free_space / 1e9:.1f} GB free.")

    download_range(remote.url, start, end)

    remote.use_local_copy(PARTIAL_FILE, start, end)
    extract(archive, wanted)

    os.remove(PARTIAL_FILE)
    fix_folder_names()
    print(f"Done! Dataset is in {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
