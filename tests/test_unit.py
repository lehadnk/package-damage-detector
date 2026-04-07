import fiftyone.zoo as foz
import fiftyone as fo

def test_smth():
    dataset = foz.load_zoo_dataset(
        "open-images-v7",
        split="train",
        classes=["Cardboard box"],
        max_samples=10,
    )

    session = fo.launch_app(dataset)
    session.wait()