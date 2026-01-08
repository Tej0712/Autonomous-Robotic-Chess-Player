# Complete chess game state
string current_fen        # Current board position in FEN
string player_to_move     # "white" or "black"
bool game_over            # Whether the game has ended
string game_result        # "white_wins", "black_wins", "draw", "ongoing"
int32 move_number         # Current move number
string[] move_history     # History of moves made
bool is_check             # Whether the current player is in check
bool is_checkmate         # Whether the current player is in checkmate
bool is_stalemate         # Whether the game is in stalemate
