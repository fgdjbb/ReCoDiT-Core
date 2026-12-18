import torchvision
from torchvision import tv_tensors
import torchvision.transforms.v2 as T
torchvision.datapoints=tv_tensors
tv_tensors.BoundingBox=tv_tensors.BoundingBoxes
T.ToImageTensor=T.ToImage
T.ConvertDtype=T.ToDtype
T.SanitizeBoundingBox=T.SanitizeBoundingBoxes
from src.core import YAMLConfig
from src.data.coco import mscoco_label2category
