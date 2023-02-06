"""
In this file, you will implement generic search algorithms which are called by Pacman agents.
"""

def depthFirstSearch(problem):
    """
    Search the deepest nodes in the search tree first [p 85].

    Your search algorithm needs to return a list of actions that reaches the goal.
    Make sure to implement a graph search algorithm [Fig. 3.7].

    To get started, you might want to try some of these simple commands to
    understand the search problem that is being passed in:
    """

    # print("Start: %s" % (str(problem.startingState())))
    # print("Is the start a goal?: %s" % (problem.isGoal(problem.startingState())))
    # print("Start's successors: %s" % (problem.successorStates(problem.startingState())))

    # *** Your Code Here ***
    from pacai.util import stack

    s = stack.Stack()
    actions = []
    visited = []

    s.push((problem.startingState(), [], 1))

    while(len(s) != 0):
        (state, action, _) = s.pop()
        actions = action
        if(problem.isGoal(state)):
            return actions

        if(state not in visited):
            visited.append(state)

            successorStates = problem.successorStates(state)
            for n in successorStates:
                (loc, action, _) = n
                if(loc not in visited):
                    s.push((loc, actions + [action], 1))

    return actions

def breadthFirstSearch(problem):
    """
    Search the shallowest nodes in the search tree first. [p 81]
    """

    # *** Your Code Here ***
    from pacai.util import queue

    q = queue.Queue()
    actions = []
    visited = []

    q.push((problem.startingState(), [], 1))

    while(len(q) != 0):
        (state, action, _) = q.pop()
        actions = action
        if(problem.isGoal(state)):
            return actions

        if(state not in visited):
            visited.append(state)

            successorStates = problem.successorStates(state)
            for n in successorStates:
                (loc, action, _) = n
                if(loc not in visited):
                    q.push((loc, actions + [action], 1))

def uniformCostSearch(problem):
    """
    Search the node of least total cost first.
    """

    # *** Your Code Here ***
    from pacai.util import priorityQueue

    pq = priorityQueue.PriorityQueue()
    actions = []
    visited = []

    pq.push((problem.startingState(), [], 1), 1)

    while(len(pq) != 0):
        (state, action, _) = pq.pop()
        actions = action
        if(problem.isGoal(state)):
            return actions

        if(state not in visited):
            visited.append(state)

            successorStates = problem.successorStates(state)

            for n in successorStates:
                (loc, action, _) = n
                cost = problem.actionsCost(actions + [action])
                if(loc not in visited):
                    pq.push((loc, actions + [action], 1), cost)

    return actions

def aStarSearch(problem, heuristic):
    """
    Search the node that has the lowest combined cost and heuristic first.
    """

    # *** Your Code Here ***
    from pacai.util import priorityQueue

    pq = priorityQueue.PriorityQueue()
    actions = []
    visited = []

    pq.push((problem.startingState(), [], 1), 1)

    while(len(pq) != 0):
        (state, action, _) = pq.pop()
        actions = action
        if(problem.isGoal(state)):
            return actions

        if(state not in visited):
            visited.append(state)

            successorStates = problem.successorStates(state)

            for n in successorStates:
                (loc, action, _) = n
                cost = problem.actionsCost(actions + [action])
                h = heuristic(loc, problem)
                if(loc not in visited):
                    pq.push((loc, actions + [action], 1), cost + h)

    return actions
