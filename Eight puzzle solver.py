import heapq
from collections import defaultdict
from typing import List, Tuple, Set


class PuzzleState:
    """Represents a state of the 8-puzzle"""

    def __init__(self, puzzle: Tuple[int, ...], moves: int = 0, parent_state=None, move_desc: str = ""):
        """
        Initialize a puzzle state

        Args:
            puzzle: Tuple of 9 elements (0-8) representing the puzzle
            moves: Number of moves taken to reach this state (g(n))
            parent_state: Reference to the parent state
            move_desc: Description of the move taken
        """
        self.puzzle = puzzle
        self.moves = moves  # g(n) - cost from start
        self.parent_state = parent_state
        self.move_desc = move_desc

    def get_blank_position(self) -> int:
        """Find the position of blank (0) in the puzzle"""
        return self.puzzle.index(0)

    def get_successor_states(self) -> List['PuzzleState']:
        """
        Generate all valid successor states

        Returns:
            List of valid successor states (moving blank up, down, left, right)
        """
        successors = []
        blank_pos = self.get_blank_position()

        # Convert position to row, col coordinates (3x3 grid)
        row = blank_pos // 3
        col = blank_pos % 3

        # Define possible moves: (new_row, new_col, move_name)
        moves = []
        if row > 0:  # Can move up (swap with tile above)
            moves.append((row - 1, col, "Move Up"))
        if row < 2:  # Can move down
            moves.append((row + 1, col, "Move Down"))
        if col > 0:  # Can move left
            moves.append((row, col - 1, "Move Left"))
        if col < 2:  # Can move right
            moves.append((row, col + 1, "Move Right"))

        # Generate successor states
        for new_row, new_col, move_name in moves:
            new_pos = new_row * 3 + new_col
            # Create new puzzle by swapping blank with the tile
            new_puzzle = list(self.puzzle)
            new_puzzle[blank_pos], new_puzzle[new_pos] = new_puzzle[new_pos], new_puzzle[blank_pos]

            successor = PuzzleState(
                tuple(new_puzzle),
                self.moves + 1,
                self,
                f"{move_name} (swap {self.puzzle[new_pos]} with blank)"
            )
            successors.append(successor)

        return successors

    def heuristic(self) -> int:
        """
        Manhattan Distance Heuristic (h(n))
        Calculate sum of distances of each tile from its goal position

        Returns:
            Manhattan distance score
        """
        goal = (1, 2, 3, 4, 5, 6, 7, 8, 0)
        distance = 0

        for i in range(9):
            if self.puzzle[i] != 0:  # Ignore blank
                current_row, current_col = i // 3, i % 3
                goal_pos = goal.index(self.puzzle[i])
                goal_row, goal_col = goal_pos // 3, goal_pos % 3
                distance += abs(current_row - goal_row) + abs(current_col - goal_col)

        return distance

    def evaluation_function(self) -> int:
        """
        Evaluation function f(n) = g(n) + h(n)
        g(n) = cost from start (number of moves)
        h(n) = heuristic estimate to goal

        Returns:
            f(n) score for A* algorithm
        """
        return self.moves + self.heuristic()

    def is_goal(self) -> bool:
        """Check if current state is the goal state"""
        return self.puzzle == (1, 2, 3, 4, 5, 6, 7, 8, 0)

    def __lt__(self, other) -> bool:
        """For priority queue comparison"""
        return self.evaluation_function() < other.evaluation_function()

    def __eq__(self, other) -> bool:
        """Check equality of puzzle states"""
        return self.puzzle == other.puzzle

    def __hash__(self) -> int:
        """Make state hashable for set operations"""
        return hash(self.puzzle)

    def __repr__(self) -> str:
        """String representation of the puzzle"""
        result = ""
        for i in range(9):
            if i % 3 == 0 and i != 0:
                result += "\n"
            result += str(self.puzzle[i] if self.puzzle[i] != 0 else "_") + " "
        return result


class EightPuzzleAgent:
    """Goal-based intelligent agent for solving 8-puzzle using A* algorithm"""

    def __init__(self, initial_state: Tuple[int, ...]):
        """
        Initialize the agent with an initial puzzle state

        Args:
            initial_state: Tuple of 9 elements representing initial puzzle configuration
        """
        self.initial_state = initial_state
        self.goal_state = (1, 2, 3, 4, 5, 6, 7, 8, 0)
        self.open_set = []  # Priority queue (frontier)
        self.closed_set = set()  # Explored states
        self.solution_path = []
        self.states_explored = 0

    def solve_with_astar(self) -> bool:
        """
        Solve the puzzle using A* algorithm

        Returns:
            True if solution found, False otherwise
        """
        print("=" * 70)
        print("8-PUZZLE SOLVER - GOAL-BASED AGENT WITH A* ALGORITHM")
        print("=" * 70)

        # Initialize with start state
        start_state = PuzzleState(self.initial_state, 0)

        print("\nINITIAL STATE:")
        print(start_state)
        print(f"\nGoal State:\n1 2 3\n4 5 6\n7 8 _\n")

        # Add start state to open set (priority queue)
        heapq.heappush(self.open_set, (start_state.evaluation_function(), id(start_state), start_state))

        while self.open_set:
            # Get state with lowest f(n) = g(n) + h(n)
            _, _, current_state = heapq.heappop(self.open_set)

            self.states_explored += 1

            # Check if goal reached
            if current_state.is_goal():
                print(f"\n✓ GOAL STATE REACHED!")
                print(f"States explored: {self.states_explored}")
                self._reconstruct_path(current_state)
                return True

            # Add current state to closed set (already explored)
            self.closed_set.add(current_state)

            # Generate and evaluate successor states
            successors = current_state.get_successor_states()

            for successor in successors:
                # Skip if already explored
                if successor in self.closed_set:
                    continue

                # Add successor to open set if not already there
                # (In practice, we should check for duplicates in open set too)
                heapq.heappush(
                    self.open_set,
                    (successor.evaluation_function(), id(successor), successor)
                )

        return False

    def _reconstruct_path(self, goal_state: PuzzleState) -> None:
        """Reconstruct and display the solution path"""
        # Trace back from goal to start
        path = []
        current = goal_state

        while current is not None:
            path.append(current)
            current = current.parent_state

        path.reverse()
        self.solution_path = path

        self._display_solution()

    def _display_solution(self) -> None:
        """Display the complete solution path"""
        print("\n" + "=" * 70)
        print("SOLUTION PATH")
        print("=" * 70)

        for idx, state in enumerate(self.solution_path):
            print(f"\nStep {idx}: {state.move_desc if idx > 0 else 'Initial State'}")
            print(f"Moves taken g(n): {state.moves}")
            print(f"Heuristic h(n): {state.heuristic()}")
            print(f"Evaluation f(n)=g(n)+h(n): {state.evaluation_function()}")
            print(state)
            print("-" * 70)

        print(f"\n{'=' * 70}")
        print("SOLUTION SUMMARY")
        print("=" * 70)
        print(f"Total Moves (Cost): {self.solution_path[-1].moves}")
        print(f"States in solution path: {len(self.solution_path)}")
        print(f"Total states explored: {self.states_explored}")
        print(f"\nMove Sequence:")
        for i, state in enumerate(self.solution_path[1:], 1):
            print(f"  {i}. {state.move_desc}")


def main():
    """Main function to demonstrate the puzzle solver"""

    # Example initial state (you can modify this)
    # Using a solvable configuration
    initial_puzzle = (
        1, 2, 3,
        4, 0, 5,
        7, 8, 6
    )

    print("\nExample 1: Easy Configuration")
    agent = EightPuzzleAgent(initial_puzzle)
    agent.solve_with_astar()

    # More challenging configuration
    print("\n\n" + "=" * 70)
    print("\nExample 2: More Challenging Configuration")
    print("=" * 70)

    initial_puzzle_2 = (
        1, 2, 3,
        0, 5, 4,
        8, 7, 6
    )

    agent2 = EightPuzzleAgent(initial_puzzle_2)
    agent2.solve_with_astar()

    # Complex configuration
    print("\n\n" + "=" * 70)
    print("\nExample 3: Complex Configuration")
    print("=" * 70)

    initial_puzzle_3 = (
        2, 1, 3,
        4, 5, 6,
        7, 8, 0
    )

    agent3 = EightPuzzleAgent(initial_puzzle_3)
    agent3.solve_with_astar()


if __name__ == "__main__":
    main()