from fastapi import Request


def get_graph(request: Request):
    """컴파일된 LangGraph 그래프 인스턴스를 주입한다."""
    return request.app.state.graph


def get_optimizer(request: Request):
    """SkillOptimizer 인스턴스를 주입한다."""
    return request.app.state.optimizer


def get_skill_doc(request: Request) -> str:
    """앱 수준에서 관리되는 현재 skill_doc을 주입한다."""
    return request.app.state.skill_doc


def get_llm_type(request: Request) -> str:
    return request.app.state.llm_type
