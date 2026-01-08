# Chess move information
string from_square        # Source square (e.g., "e2")
string to_square          # Destination square (e.g., "e4")
string piece_type         # Type of piece being moved
string move_notation      # UCI notation (e.g., "e2e4")
string algebraic_notation # Algebraic notation (e.g., "e4")
bool is_capture           # Whether this move captures a piece
bool is_castle            # Whether this is a castling move
bool is_promotion         # Whether this is a pawn promotion
string promotion_piece    # Piece to promote to (if applicable)
