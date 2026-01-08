def image_to_fen(detections, grid_size=8):
    """
    Convert YOLO chess piece detections to FEN string.
    detections = [(cls, x, y), ...] with cls like 'wP', 'bK'
    """
    board = [["" for _ in range(grid_size)] for _ in range(grid_size)]
    for cls, x, y in detections:
        row = int(y * grid_size)
        col = int(x * grid_size)
        if 0 <= row < grid_size and 0 <= col < grid_size:
            board[row][col] = cls

    piece_map = {
        "wP": "P", "wN": "N", "wB": "B", "wR": "R", "wQ": "Q", "wK": "K",
        "bP": "p", "bN": "n", "bB": "b", "bR": "r", "bQ": "q", "bK": "k"
    }

    fen_rows = []
    for row in board:
        fen_row, empty = "", 0
        for cell in row:
            if cell == "":
                empty += 1
            else:
                if empty > 0:
                    fen_row += str(empty)
                    empty = 0
                fen_row += piece_map.get(cell, "?")
        if empty > 0:
            fen_row += str(empty)
        fen_rows.append(fen_row)
    return "/".join(fen_rows)

if __name__ == "__main__":
    detections = [("wP", 0.1, 0.9), ("bK", 0.5, 0.1)]
    print(image_to_fen(detections))
