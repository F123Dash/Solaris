import config


def test_config_paths_resolve():
    assert config.path("raw_solexs").name == "raw_solexs"
    assert config.load("bands")["solexs"]["detector"] == "SDD2"
