"""Set the MuJoCo compiler flag on the in-memory model only."""
from contextlib import contextmanager
from unittest.mock import patch
import xml.etree.ElementTree as ET


@contextmanager
def serial_compiler():
    parse = ET.parse
    def read(path,*args,**kwargs):
        tree = parse(path,*args,**kwargs)
        if str(path).endswith("/work/arm/model_10.xml"):
            tree.getroot().find("compiler").set("usethread","false")
        return tree
    with patch.object(ET,"parse",read):
        yield
