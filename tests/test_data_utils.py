from src.config import CLASS_NAMES, IMAGE_SIZE

def test_project_class_configuration():
    assert CLASS_NAMES == ["bird", "drone"]
    assert IMAGE_SIZE == (224, 224)
