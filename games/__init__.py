"""Interactive mini-games package for EMMA AI Humanoid Robot."""

from games.emma_games import (
    RPS_CHOICES,
    decide_rps_winner,
    parse_rps_choice,
    play_reflex_duel,
    play_stone_paper_scissors,
    play_trivia_quiz,
)

__all__ = [
    "RPS_CHOICES",
    "decide_rps_winner",
    "parse_rps_choice",
    "play_reflex_duel",
    "play_stone_paper_scissors",
    "play_trivia_quiz",
]
