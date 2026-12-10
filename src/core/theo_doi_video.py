"""KHỞI TẠO VÀ QUẢN LÝ THEO DÕI XE QUA NHIỀU FRAME VIDEO."""

from src.core.ghep_dau_voi_xe import RiderTrackRegistry


def tao_bo_theo_doi():
    """Tạo bộ nhớ quản lý các xe đã được gán mã theo dõi."""
    return RiderTrackRegistry()


__all__ = ["RiderTrackRegistry", "tao_bo_theo_doi"]
