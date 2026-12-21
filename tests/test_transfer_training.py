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


def test_dynamic_grouping_and_bn_freeze_do_not_depend_on_layer_index_22():
    from torch import nn
    from models.custom_modules import ResidualBiFPN

    model = build_custom_model().model
    # Insert an extra Identity layer at index 10 so ResidualBiFPN shifts from 22 to 23
    layers = list(model.model)
    layers.insert(10, nn.Identity())
    model.model = nn.Sequential(*layers)
    assert not isinstance(model.model[22], ResidualBiFPN)
    assert isinstance(model.model[23], ResidualBiFPN)

    for module in list(model.model)[:10]:
        for parameter in module.parameters():
            parameter.requires_grad = False

    trainer = TrafficTransferTrainer.__new__(TrafficTransferTrainer)
    trainer.args = SimpleNamespace(freeze=10)
    trainer.model = model
    optimizer = trainer.build_optimizer(model, lr=0.01)

    bifpn_param_ids = {id(p) for p in model.model[23].parameters() if p.requires_grad}
    head_param_ids = {id(p) for p in model.model[-1].parameters() if p.requires_grad}
    new_group_ids = set()
    pretrained_group_ids = set()
    for group in optimizer.param_groups:
        ids = {id(p) for p in group["params"]}
        if group["traffic_group"].startswith("new_branch"):
            assert group["lr"] == 0.01
            new_group_ids |= ids
        else:
            assert group["lr"] == 0.0001
            pretrained_group_ids |= ids

    assert new_group_ids == bifpn_param_ids
    assert head_param_ids.issubset(pretrained_group_ids)

    # Verify _model_train freezes pretrained BatchNorm stats while keeping custom branch BNs trainable
    from models.custom_modules import collect_custom_branch

    trainer.freeze_layer_names = []
    trainer._model_train()

    custom_modules, _ = collect_custom_branch(model)
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            if module in custom_modules:
                assert module.training is True
            else:
                assert module.training is False

