from pathlib import Path
import sys
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from game.agents.models import Plan, PlanStep, WorldContext
from game.agents.plan_validator import PlanValidator


class ExtendedActionValidatorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.validator = PlanValidator()

        self.world = WorldContext(
            agent_id="npc_doctor",
            location_id="clinic",
            nearby_entities=[
                "player",
                "npc_mayor",
                "npc_witness",
            ],
            available_actions=[
                "talk",
                "move",
                "inspect",
                "wait",
                "propose_trade",
                "accept_trade",
                "reject_trade",
                "promise",
                "form_team",
                "choose_cooperate",
                "choose_betray",
                "assign_duty",
                "vote_exile",
                "listen_in",
            ],
            reachable_locations=[
                "clinic_archive",
                "town_square",
            ],
            interactable_targets=[
                "medicine_box",
                "clinic_archive",
            ],
            world_facts={},
        )

    def validate_step(
        self,
        step: PlanStep,
    ):
        plan = Plan(
            agent_id="npc_doctor",
            goal_id="test_extended_action",
            steps=[step],
        )

        return self.validator.validate(plan, self.world)

    def test_valid_propose_trade(self) -> None:
        result = self.validate_step(
            PlanStep(
                action="propose_trade",
                target_id="npc_mayor",
                purpose="用药品交换食物",
                parameters={
                    "offer": {
                        "medicine": 1,
                    },
                    "request": {
                        "food": 2,
                    },
                },
            )
        )

        self.assertTrue(result.is_valid, result.errors)

    def test_valid_accept_trade(self) -> None:
        result = self.validate_step(
            PlanStep(
                action="accept_trade",
                target_id="npc_mayor",
                purpose="接受镇长提出的交易",
                parameters={
                    "trade_id": "trade_001",
                    "give": {"food": 1},
                    "receive": {"water": 1},
                },
            )
        )

        self.assertTrue(result.is_valid, result.errors)

    def test_valid_reject_trade(self) -> None:
        result = self.validate_step(
            PlanStep(
                action="reject_trade",
                target_id="npc_mayor",
                purpose="拒绝不公平的交易",
                parameters={
                    "trade_id": "trade_002",
                    "reason": "交换比例不合理",
                },
            )
        )

        self.assertTrue(result.is_valid, result.errors)

    def test_valid_promise(self) -> None:
        result = self.validate_step(
            PlanStep(
                action="promise",
                target_id="npc_witness",
                purpose="承诺保护目击者",
                parameters={
                    "promise_id": "promise_001",
                    "content": "今晚保护目击者的安全",
                    "deadline": "day_2_night",
                },
            )
        )

        self.assertTrue(result.is_valid, result.errors)

    def test_valid_form_team(self) -> None:
        result = self.validate_step(
            PlanStep(
                action="form_team",
                target_id="npc_mayor",
                purpose="组成仓库调查小队",
                parameters={
                    "team_id": "team_warehouse",
                    "objective": "调查仓库异常",
                    "members": [
                        "npc_doctor",
                        "npc_mayor",
                    ],
                },
            )
        )

        self.assertTrue(result.is_valid, result.errors)

    def test_valid_choose_cooperate(self) -> None:
        result = self.validate_step(
            PlanStep(
                action="choose_cooperate",
                target_id="npc_mayor",
                purpose="在资源分配中选择合作",
                parameters={
                    "interaction_id": "interaction_001",
                },
            )
        )

        self.assertTrue(result.is_valid, result.errors)

    def test_valid_choose_betray(self) -> None:
        result = self.validate_step(
            PlanStep(
                action="choose_betray",
                target_id="npc_mayor",
                purpose="在资源分配中选择背叛",
                parameters={
                    "interaction_id": "interaction_002",
                },
            )
        )

        self.assertTrue(result.is_valid, result.errors)

    def test_valid_assign_duty(self) -> None:
        result = self.validate_step(
            PlanStep(
                action="assign_duty",
                target_id="npc_witness",
                purpose="安排目击者负责夜间观察",
                parameters={
                    "duty": "night_watch",
                    "shift": "night",
                    "location_id": "town_square",
                },
            )
        )

        self.assertTrue(result.is_valid, result.errors)

    def test_valid_vote_exile(self) -> None:
        result = self.validate_step(
            PlanStep(
                action="vote_exile",
                target_id="npc_witness",
                purpose="投票放逐可疑成员",
                parameters={
                    "round_id": "day_3_vote",
                    "reason": "多次隐瞒重要情报",
                },
            )
        )

        self.assertTrue(result.is_valid, result.errors)

    def test_valid_listen_in(self) -> None:
        result = self.validate_step(
            PlanStep(
                action="listen_in",
                target_id="npc_mayor",
                purpose="偷听镇长与目击者的对话",
                parameters={
                    "conversation_id": "conversation_001",
                    "participants": [
                        "npc_mayor",
                        "npc_witness",
                    ],
                },
            )
        )

        self.assertTrue(result.is_valid, result.errors)

    def test_rejects_missing_trade_offer(self) -> None:
        result = self.validate_step(
            PlanStep(
                action="propose_trade",
                target_id="npc_mayor",
                purpose="尝试提出不完整的交易",
                parameters={
                    "request": {
                        "food": 2,
                    },
                },
            )
        )

        self.assertFalse(result.is_valid)
        self.assertIn(
            "missing required parameter 'offer'",
            "\n".join(result.errors),
        )

    def test_rejects_wrong_trade_parameter_type(self) -> None:
        result = self.validate_step(
            PlanStep(
                action="propose_trade",
                target_id="npc_mayor",
                purpose="使用错误格式提出交易",
                parameters={
                    "offer": "medicine: 1",
                    "request": {
                        "food": 2,
                    },
                },
            )
        )

        self.assertFalse(result.is_valid)
        self.assertIn(
            "parameter 'offer' must be dict",
            "\n".join(result.errors),
        )

    def test_rejects_trade_target_not_nearby(self) -> None:
        result = self.validate_step(
            PlanStep(
                action="propose_trade",
                target_id="npc_unknown",
                purpose="向不在附近的人提出交易",
                parameters={
                    "offer": {
                        "medicine": 1,
                    },
                    "request": {
                        "food": 2,
                    },
                },
            )
        )

        self.assertFalse(result.is_valid)
        self.assertIn(
            "target 'npc_unknown' is not nearby",
            "\n".join(result.errors),
        )

    def test_rejects_missing_target_id(self) -> None:
        result = self.validate_step(
            PlanStep(
                action="promise",
                target_id=None,
                purpose="没有指定承诺对象",
                parameters={
                    "promise_id": "promise_missing_target",
                    "content": "提供保护",
                },
            )
        )

        self.assertFalse(result.is_valid)
        self.assertIn(
            "promise requires target_id",
            "\n".join(result.errors),
        )

    def test_rejects_accept_trade_without_trade_id(self) -> None:
        result = self.validate_step(
            PlanStep(
                action="accept_trade",
                target_id="npc_mayor",
                purpose="接受一个没有编号的交易",
                parameters={},
            )
        )

        self.assertFalse(result.is_valid)
        self.assertIn(
            "missing required parameter 'trade_id'",
            "\n".join(result.errors),
        )

    def test_rejects_wait_with_target(self) -> None:
        result = self.validate_step(
            PlanStep(
                action="wait",
                target_id="npc_mayor",
                purpose="错误地为等待动作设置目标",
                parameters={},
            )
        )

        self.assertFalse(result.is_valid)
        self.assertIn(
            "wait must not contain target_id",
            "\n".join(result.errors),
        )

    def test_rejects_action_not_available_in_world(self) -> None:
        self.world.available_actions.remove("vote_exile")

        result = self.validate_step(
            PlanStep(
                action="vote_exile",
                target_id="npc_witness",
                purpose="当前阶段不允许进行放逐投票",
                parameters={
                    "round_id": "day_3_vote",
                },
            )
        )

        self.assertFalse(result.is_valid)
        self.assertIn(
            "action 'vote_exile' is not available",
            "\n".join(result.errors),
        )

    def test_rejects_unknown_action(self) -> None:
        # 即使世界误把未知动作列入 available_actions，
        # Role2 仍然会因为没有动作合同而拒绝它。
        self.world.available_actions.append(
            "teleport_secretly"
        )

        result = self.validate_step(
            PlanStep(
                action="teleport_secretly",
                target_id="warehouse",
                purpose="执行未定义动作",
                parameters={},
            )
        )

        self.assertFalse(result.is_valid)
        self.assertIn(
            "action 'teleport_secretly' is not supported",
            "\n".join(result.errors),
        )

    def test_rejects_plan_with_more_than_five_steps(self) -> None:
        plan = Plan(
            agent_id="npc_doctor",
            goal_id="test_too_many_steps",
            steps=[
                PlanStep(
                    action="wait",
                    target_id=None,
                    purpose=f"等待步骤 {index}",
                    parameters={},
                )
                for index in range(6)
            ],
        )

        result = self.validator.validate(
            plan,
            self.world,
        )

        self.assertFalse(result.is_valid)
        self.assertIn(
            "plan contains more than 5 steps",
            "\n".join(result.errors),
        )

if __name__ == "__main__":
    unittest.main()
