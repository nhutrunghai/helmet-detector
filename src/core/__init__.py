"""CÁC MODULE CỐT LÕI CHO NHẬN DIỆN, XỬ LÝ ẢNH VÀ THEO DÕI."""

# Tương thích tạm thời với các bài kiểm thử hoặc mã cũ đã import tên tiếng Anh.
# Các file tiếng Anh không còn nằm trong thư mục src/core.
import sys

from src.core import ghep_dau_voi_xe as _ghep_dau_voi_xe
from src.core import xu_ly_anh as _xu_ly_anh
from src.core import xac_minh_video as _xac_minh_video
from src.interface.pages import phan_tich_anh as _phan_tich_anh

sys.modules.setdefault(__name__ + ".detector", _xu_ly_anh)
sys.modules.setdefault(__name__ + ".tracking", _ghep_dau_voi_xe)
sys.modules.setdefault(__name__ + ".temporal", _xac_minh_video)
sys.modules.setdefault(__name__ + ".image_analysis", _phan_tich_anh)
