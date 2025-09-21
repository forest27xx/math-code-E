import logging
from data_loader import CSV1DLoader

# Configure logging for debugging
logging.basicConfig(level=logging.DEBUG,
                    format='%(asctime)s - %(levelname)s - %(message)s')


def test_csv_loader():
    root_dir = r"E:\\Forest\\Desktop\\数学建模E题\\数据集\\csv数据集\\源域数据集\\12kHz_DE_data\\B\\0007"
    try:
        loader = CSV1DLoader(root_dir=root_dir, recursive=True,
                             segment_length=20000, samples_per_file=1)
        print(f"Number of samples in loader: {len(loader)}")
        if len(loader) > 0:
            sample, label = loader[0]
            print(f"Sample shape: {sample.shape}, Label: {label}")
        else:
            print("No samples found in the dataset.")
    except Exception as e:
        logging.error(f"Error during CSV1DLoader test: {e}")


if __name__ == "__main__":
    test_csv_loader()
