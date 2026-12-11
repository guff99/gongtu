"""Exam route assignments and labels for offline evaluation."""

EXAM_ROUTES: dict[str, str] = {
    **dict.fromkeys(("q01", "q04", "q05", "q06", "q07", "q10", "q11", "q12", "q13"),
                    "descriptive_geometry"),
    **dict.fromkeys(("q02", "q03", "q08", "q09", "q14", "q15", "q16", "q17", "q18"),
                    "solid_orthographic"),
}

ROUTE_LABELS: dict[str, str] = {
    "descriptive_geometry": "画法几何",
    "solid_orthographic": "立体三视图",
    "mechanical_part": "机械零件",
    "unsupported": "不支持",
}

FAILURE_STAGE_LABELS: dict[str, str] = {
    "input_routing": "输入路由",
    "registration_deskew": "配准与纠偏",
    "draft_parse_ast": "草稿解析与 AST 校验",
    "sandbox_timeout_transport": "沙箱超时与通信",
    "brep_kernel": "B-rep 建模内核",
    "hlr_projection": "消隐投影",
    "verifier_polarity": "可见性校验",
    "export_postcheck": "导出后检查",
}
