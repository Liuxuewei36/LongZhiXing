from types import SimpleNamespace
from core.training import TrafficTransferTrainer
from models.custom_modules import build_custom_model


def test_lr_groups_train_new_branch_and_preserved_head_without_duplicates():
    model = build_custom_model().model
    for module in list(model.model)[:10]:
        for parameter in module.parameters():
            parameter.requires_grad = False
    trainer = TrafficTransferTrainer.__new__(TrafficTransferTrainer)
    trainer.args = SimpleNamespace(freeze=10)
    optimizer = trainer.build_optimizer(model, lr=0.01)
    assigned = []
    for group in optimizer.param_groups:
        assigned.extend(id(p) for p in group["params"])
        assert group["lr"] == (
            0.01 if group["traffic_group"].startswith("new_branch") else 0.0001
        )
    expected = {id(p) for p in model.parameters() if p.requires_grad}
    assert len(assigned) == len(set(assigned))
    assert set(assigned) == expected
    assert all(p.requires_grad for p in model.model[22].parameters())
    assert any(p.requires_grad for p in model.model[-1].parameters())
