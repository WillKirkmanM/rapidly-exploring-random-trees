use rand::Rng;

// --- 1. Core Data Structures ---

/// Represents a 2D point or configuration (state)
#[derive(Debug, Clone, Copy, PartialEq)]
struct Point {
    x: f64,
    y: f64,
}

impl Point {
    fn new(x: f64, y: f64) -> Self {
        Point { x, y }
    }

    /// Calculate Euclidean distance to another point
    fn dist(&self, other: &Point) -> f64 {
        ((self.x - other.x).powi(2) + (self.y - other.y).powi(2)).sqrt()
    }

    /// Steer from this point towards a target point by a fixed `step_size`
    fn steer(&self, to: &Point, step_size: f64) -> Point {
        let d = self.dist(to);
        if d < step_size {
            // If the target is closer than the step size, just return the target
            *to
        } else {
            // Otherwise, move `step_size` in the direction of `to`
            let ratio = step_size / d;
            Point {
                x: self.x + (to.x - self.x) * ratio,
                y: self.y + (to.y - self.y) * ratio,
            }
        }
    }
}

/// A node in the RRT tree
/// We use a `Vec<NodeData>` to store the tree, where the index is the node's ID.
#[derive(Debug, Clone)]
struct NodeData {
    state: Point,
    /// The ID (index in the `Vec`) of the parent node. `None` for the root.
    parent_id: Option<usize>,
}

/// Represents a simple rectangular obstacle
#[derive(Debug)]
struct Rect {
    x_min: f64,
    y_min: f64,
    x_max: f64,
    y_max: f64,
}

impl Rect {
    /// Check if a point is inside the rectangle
    fn contains(&self, p: &Point) -> bool {
        p.x >= self.x_min && p.x <= self.x_max && p.y >= self.y_min && p.y <= self.y_max
    }

    /// Check if a line segment (p1 -> p2) intersects the rectangle.
    /// This is a simplified check that discretises the line.
    /// A robust implementation would use a geometric line-segment/rectangle intersection algorithm.
    fn intersects_line(&self, p1: &Point, p2: &Point) -> bool {
        // Simple check: discretise the line into 10 steps
        let steps = 10;
        for i in 0..=steps {
            let t = i as f64 / steps as f64;
            let p = Point {
                x: p1.x + (p2.x - p1.x) * t,
                y: p1.y + (p2.y - p1.y) * t,
            };
            if self.contains(&p) {
                return true;
            }
        }
        false
    }
}

/// Represents the configuration space (C-space)
struct Environment {
    width: f64,
    height: f64,
    obstacles: Vec<Rect>,
}

impl Environment {
    /// Generate a random sample point within the environment bounds
    fn sample(&self) -> Point {
        let mut rng = rand::rng();
        Point {
            x: rng.random_range(0.0..=self.width),
            y: rng.random_range(0.0..=self.height),
        }
    }

    /// Check if the path between two points is free of collisions
    fn is_collision_free(&self, p1: &Point, p2: &Point) -> bool {
        !self.obstacles.iter().any(|obs| obs.intersects_line(p1, p2))
    }
}

// --- 2. The RRT Algorithm ---

struct RRT {
    /// The tree is stored as a list of nodes. The index is the ID.
    tree: Vec<NodeData>,
    env: Environment,
    step_size: f64,
    goal: Point,
    goal_threshold: f64,
}

impl RRT {
    /// Create a new RRT planner
    fn new(start: Point, goal: Point, env: Environment, step_size: f64, goal_threshold: f64) -> Self {
        let start_node = NodeData { state: start, parent_id: None };
        RRT {
            tree: vec![start_node], // Initialise tree with the start node
            env,
            step_size,
            goal,
            goal_threshold,
        }
    }

    /// Find the ID and data of the nearest node in the tree to a given sample point
    fn find_nearest(&self, sample: &Point) -> (usize, &NodeData) {
        self.tree
            .iter()
            .enumerate()
            .min_by(|(_, node_a), (_, node_b)| {
                node_a.state.dist(sample).partial_cmp(&node_b.state.dist(sample)).unwrap()
            })
            .unwrap() // The tree is never empty
    }

    /// Add a new node to the tree
    fn add_node(&mut self, state: Point, parent_id: usize) -> usize {
        let new_id = self.tree.len();
        let new_node = NodeData { state, parent_id: Some(parent_id) };
        self.tree.push(new_node);
        new_id
    }

    /// Check if a state is within the goal threshold
    fn is_near_goal(&self, state: &Point) -> bool {
        state.dist(&self.goal) < self.goal_threshold
    }

    /// Reconstruct the path from a goal node ID back to the start
    fn reconstruct_path(&self, goal_node_id: usize) -> Vec<Point> {
        let mut path = Vec::new();
        let mut current_id_opt = Some(goal_node_id);

        while let Some(current_id) = current_id_opt {
            let node = &self.tree[current_id];
            path.push(node.state);
            current_id_opt = node.parent_id;
        }

        path.reverse(); // Path is from goal to start, so reverse it
        path
    }

    /// Run the RRT algorithm for a maximum number of iterations
    fn build(&mut self, max_iter: usize) -> Option<Vec<Point>> {
        for i in 0..max_iter {
            // 1. Sample a random point
            let q_rand = self.env.sample();

            // 2. Find the nearest node in the tree
            let (q_near_id, q_near_node) = self.find_nearest(&q_rand);
            let q_near_state = q_near_node.state;

            // 3. Steer from the nearest node towards the random sample
            let q_new_state = q_near_state.steer(&q_rand, self.step_size);

            // 4. Check if the path from q_near to q_new is collision-free
            if self.env.is_collision_free(&q_near_state, &q_new_state) {
                // 5. Add the new node to the tree
                let q_new_id = self.add_node(q_new_state, q_near_id);

                // 6. Check if the new node is near the goal
                if self.is_near_goal(&q_new_state) {
                    // Try to connect directly to the goal
                    if self.env.is_collision_free(&q_new_state, &self.goal) {
                        println!("Path found after {} iterations!", i + 1);
                        // Add the final goal node
                        let goal_id = self.add_node(self.goal, q_new_id);
                        // Return the reconstructed path
                        return Some(self.reconstruct_path(goal_id));
                    }
                }
            }
        }

        println!("Failed to find a path after {} iterations.", max_iter);
        None // No path found
    }
}

// --- 3. Example Usage ---

fn main() {
    // Define the environment
    let env = Environment {
        width: 100.0,
        height: 100.0,
        obstacles: vec![
            Rect { x_min: 20.0, y_min: 20.0, x_max: 40.0, y_max: 80.0 }, // A tall obstacle
            Rect { x_min: 60.0, y_min: 20.0, x_max: 80.0, y_max: 80.0 }, // Another tall obstacle
        ],
    };

    // Define start and goal
    let start = Point::new(10.0, 50.0);
    let goal = Point::new(90.0, 50.0);

    // RRT parameters
    let step_size = 5.0;        // How far to "steer" in each step
    let goal_threshold = 5.0;   // How close to the goal to be considered "found"
    let max_iter = 5000;        // Max iterations to run

    // Create and run the RRT planner
    let mut rrt = RRT::new(start, goal, env, step_size, goal_threshold);
    
    match rrt.build(max_iter) {
        Some(path) => {
            println!("Path found! ({} waypoints)", path.len());
            for (i, p) in path.iter().enumerate() {
                println!("  {}: ({:.2}, {:.2})", i, p.x, p.y);
            }
        }
        None => {
            println!("No path found.");
        }
    }
}