import random

from pacai.agents.base import BaseAgent
from pacai.agents.search.multiagent import MultiAgentSearchAgent
from pacai.core.distance import manhattan

class ReflexAgent(BaseAgent):
    """
    A reflex agent chooses an action at each choice point by examining
    its alternatives via a state evaluation function.

    The code below is provided as a guide.
    You are welcome to change it in any way you see fit,
    so long as you don't touch the method headers.
    """

    def __init__(self, index, **kwargs):
        super().__init__(index, **kwargs)

    def getAction(self, gameState):
        """
        You do not need to change this method, but you're welcome to.

        `ReflexAgent.getAction` chooses among the best options according to the evaluation function.

        Just like in the previous project, this method takes a
        `pacai.core.gamestate.AbstractGameState` and returns some value from
        `pacai.core.directions.Directions`.
        """

        # Collect legal moves.
        legalMoves = gameState.getLegalActions()

        # Choose one of the best actions.
        scores = [self.evaluationFunction(gameState, action) for action in legalMoves]
        bestScore = max(scores)
        bestIndices = [index for index in range(len(scores)) if scores[index] == bestScore]
        chosenIndex = random.choice(bestIndices)  # Pick randomly among the best.

        return legalMoves[chosenIndex]

    def evaluationFunction(self, currentGameState, action):
        """
        Design a better evaluation function here.

        The evaluation function takes in the current `pacai.bin.pacman.PacmanGameState`
        and an action, and returns a number, where higher numbers are better.
        Make sure to understand the range of different values before you combine them
        in your evaluation function.
        """

        successorGameState = currentGameState.generatePacmanSuccessor(action)

        # Useful information you can extract.
        # newPosition = successorGameState.getPacmanPosition()
        # oldFood = currentGameState.getFood()
        # newGhostStates = successorGameState.getGhostStates()
        # newScaredTimes = [ghostState.getScaredTimer() for ghostState in newGhostStates]

        # *** Your Code Here ***

        newPosition = successorGameState.getPacmanPosition()
        oldFood = currentGameState.getFood()
        newGhostStates = successorGameState.getGhostStates()

        food_dist = []
        for food_position in oldFood.asList():
            food_dist.append(manhattan(newPosition, food_position))

        ghost_dist = []
        for ghost_position in newGhostStates:
            ghost_dist.append(manhattan(newPosition, ghost_position.getPosition()))

        closest_ghost = min(ghost_dist)
        if(len(food_dist) != 0):
            closest_food = min(food_dist)
        else:
            return 0

        return successorGameState.getScore() + (closest_ghost / (closest_food + 1))

class MinimaxAgent(MultiAgentSearchAgent):
    """
    A minimax agent.

    Here are some method calls that might be useful when implementing minimax.

    `pacai.core.gamestate.AbstractGameState.getNumAgents()`:
    Get the total number of agents in the game

    `pacai.core.gamestate.AbstractGameState.getLegalActions`:
    Returns a list of legal actions for an agent.
    Pacman is always at index 0, and ghosts are >= 1.

    `pacai.core.gamestate.AbstractGameState.generateSuccessor`:
    Get the successor game state after an agent takes an action.

    `pacai.core.directions.Directions.STOP`:
    The stop direction, which is always legal, but you may not want to include in your search.

    Method to Implement:

    `pacai.agents.base.BaseAgent.getAction`:
    Returns the minimax action from the current gameState using
    `pacai.agents.search.multiagent.MultiAgentSearchAgent.getTreeDepth`
    and `pacai.agents.search.multiagent.MultiAgentSearchAgent.getEvaluationFunction`.
    """

    def __init__(self, index, **kwargs):
        super().__init__(index, **kwargs)

    def getAction(self, state):

        def maxValue(state, agent, depth):
            if(agent >= state.getNumAgents()):
                agent = 0

            depth -= 1
            if(depth < 0 or state.isLose() or state.isWin()):
                return (self.getEvaluationFunction()(state), None)

            (val, move) = (-float("inf"), "")

            legalActions = state.getLegalActions(agent)

            for action in legalActions:
                successorState = state.generateSuccessor(agent, action)
                nextAgent = agent + 1
                (val2, _) = minValue(successorState, nextAgent, depth)
                if(val2 > val):
                    (val, move) = val2, action

            return (val, move)

        def minValue(state, agent, depth):
            if(agent >= state.getNumAgents()):
                agent = 0

            depth -= 1
            if(depth < 0 or state.isLose() or state.isWin()):
                return (self.getEvaluationFunction()(state), None)

            (val, move) = (float("inf"), "")

            legalActions = state.getLegalActions(agent)

            for action in legalActions:
                successorState = state.generateSuccessor(agent, action)
                nextAgent = agent + 1
                (val2, a2) = maxValue(successorState, nextAgent, depth)
                if(val2 < val):
                    (val, move) = val2, action

            return (val, move)

        (val, move) = maxValue(state, 0, self.getTreeDepth())
        return move

class AlphaBetaAgent(MultiAgentSearchAgent):
    """
    A minimax agent with alpha-beta pruning.

    Method to Implement:

    `pacai.agents.base.BaseAgent.getAction`:
    Returns the minimax action from the current gameState using
    `pacai.agents.search.multiagent.MultiAgentSearchAgent.getTreeDepth`
    and `pacai.agents.search.multiagent.MultiAgentSearchAgent.getEvaluationFunction`.
    """

    def __init__(self, index, **kwargs):
        super().__init__(index, **kwargs)

    def getAction(self, state):

        def maxValue(state, agent, depth, alpha, beta):
            if(agent >= state.getNumAgents()):
                agent = 0

            depth -= 1
            if(depth < 0 or state.isLose() or state.isWin()):
                return (self.getEvaluationFunction()(state), None)

            (val, move) = (-float("inf"), "")

            legalActions = state.getLegalActions(agent)

            for action in legalActions:
                successorState = state.generateSuccessor(agent, action)
                nextAgent = agent + 1
                (val2, _) = minValue(successorState, nextAgent, depth, alpha, beta)
                if(val2 > val):
                    (val, move) = val2, action
                    alpha = max(alpha, val)
                elif(val >= beta):
                    return (val, move)

            return (val, move)

        def minValue(state, agent, depth, alpha, beta):
            if(agent >= state.getNumAgents()):
                agent = 0

            depth -= 1
            if(depth < 0 or state.isLose() or state.isWin()):
                return (self.getEvaluationFunction()(state), None)

            (val, move) = (float("inf"), "")

            legalActions = state.getLegalActions(agent)

            for action in legalActions:
                successorState = state.generateSuccessor(agent, action)
                nextAgent = agent + 1
                (val2, a2) = maxValue(successorState, nextAgent, depth, alpha, beta)
                if(val2 < val):
                    (val, move) = val2, action
                    beta = min(beta, val)
                if(val <= alpha):
                    return (val, move)

            return (val, move)

        alpha = -float("inf")
        beta = float("inf")
        (val, move) = maxValue(state, 0, self.getTreeDepth(), alpha, beta)
        return move

class ExpectimaxAgent(MultiAgentSearchAgent):
    """
    An expectimax agent.

    All ghosts should be modeled as choosing uniformly at random from their legal moves.

    Method to Implement:

    `pacai.agents.base.BaseAgent.getAction`:
    Returns the expectimax action from the current gameState using
    `pacai.agents.search.multiagent.MultiAgentSearchAgent.getTreeDepth`
    and `pacai.agents.search.multiagent.MultiAgentSearchAgent.getEvaluationFunction`.
    """

    def __init__(self, index, **kwargs):
        super().__init__(index, **kwargs)

    def getAction(self, state):

        def value(state, agent, depth):
            if(agent >= state.getNumAgents()):
                agent = 0

            depth -= 1
            if(depth < 0 or state.isLose() or state.isWin()):
                return (self.getEvaluationFunction()(state), None)

            if(agent == 0):
                return maxValue(state, agent, depth)
            else:
                return expValue(state, agent, depth)

        def maxValue(state, agent, depth):
            (val, move) = (-float("inf"), "")

            legalActions = state.getLegalActions(agent)

            if(len(legalActions) == 0):
                return (self.getEvaluationFunction()(state), None)

            for action in legalActions:
                successorState = state.generateSuccessor(agent, action)
                nextAgent = agent + 1
                (val2, _) = value(successorState, nextAgent, depth)
                if(val2 > val):
                    (val, move) = val2, action

            return (val, move)

        def expValue(state, agent, depth):
            (val, move) = (0, "")

            legalActions = state.getLegalActions(agent)

            if(len(legalActions) == 0):
                return (self.getEvaluationFunction()(state), None)

            probability = 0

            if(len(legalActions) != 0):
                probability = 1 / len(legalActions)
            else:
                return (self.getEvaluationFunction()(state), None)

            for action in legalActions:
                successorState = state.generateSuccessor(agent, action)
                nextAgent = agent + 1
                (val2, a2) = value(successorState, nextAgent, depth)
                val += val2 * probability
                move = action

            return (val, move)

        (val, move) = value(state, 0, self.getTreeDepth())
        return move

def betterEvaluationFunction(currentGameState):
    """
    Your extreme ghost-hunting, pellet-nabbing, food-gobbling, unstoppable evaluation function.

    DESCRIPTION: <write something here so we know what you did>
    """
    currPosition = currentGameState.getPacmanPosition()
    food = currentGameState.getFood()
    ghostStates = currentGameState.getGhostStates()

    food_dist = []
    for food_position in food.asList():
        food_dist.append((1 / manhattan(currPosition, food_position)))

    ghost_dist = []
    for ghost_position in ghostStates:
        ghost_dist.append((manhattan(currPosition, ghost_position.getPosition())))
    
    ghost_score = 0
    food_score = 0

    if(len(ghost_dist) != 0):
        ghost_score = min(ghost_dist)

    if(len(food_dist) != 0):
        food_score = min(food_dist) * 10

    return currentGameState.getScore() + food_score + ghost_score

class ContestAgent(MultiAgentSearchAgent):
    """
    Your agent for the mini-contest.

    You can use any method you want and search to any depth you want.
    Just remember that the mini-contest is timed, so you have to trade off speed and computation.

    Ghosts don't behave randomly anymore, but they aren't perfect either -- they'll usually
    just make a beeline straight towards Pacman (or away if they're scared!)

    Method to Implement:

    `pacai.agents.base.BaseAgent.getAction`
    """

    def __init__(self, index, **kwargs):
        super().__init__(index, **kwargs)
