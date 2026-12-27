//! Dialogue tree — model deliberation as a branching conversation.
//!
//! A [`DialogueNode`] is a single statement in the tree, linked to its
//! responses (children).  [`build_dialogue_tree`] constructs a tree from a
//! flat list of annotated statements, and [`find_consensus_path_nodes`] finds
//! the shortest root-to-leaf path using BFS.

use crate::PalaverError;

/// Deepest reply chain [`build_dialogue_tree`] accepts.
pub const MAX_DEPTH: usize = 1000;

/// A single node in a dialogue tree.
#[derive(Debug, Clone, PartialEq)]
pub struct DialogueNode {
    /// The content of the statement made.
    pub statement: String,
    /// Identifier for the speaker (name, index, etc.).
    pub speaker: Option<String>,
    /// Child nodes — responses to this statement.
    pub responses: Vec<DialogueNode>,
}

impl DialogueNode {
    /// Construct a leaf node (no responses).
    pub fn new(statement: impl Into<String>, speaker: Option<String>) -> Self {
        Self {
            statement: statement.into(),
            speaker,
            responses: Vec::new(),
        }
    }

    /// Add a child response node and return a mutable reference to it.
    pub fn add_response(&mut self, child: DialogueNode) -> &mut DialogueNode {
        self.responses.push(child);
        self.responses.last_mut().expect("just pushed")
    }

    /// Return `true` if this node has no responses.
    pub fn is_leaf(&self) -> bool {
        self.responses.is_empty()
    }

    /// Return the depth of the subtree rooted here (leaf = 0).
    ///
    /// Iterative. Cloning and dropping a tree still recurse, so
    /// [`build_dialogue_tree`] limits trees to [`MAX_DEPTH`].
    pub fn depth(&self) -> usize {
        let mut max_depth = 0usize;
        let mut stack: Vec<(&DialogueNode, usize)> = vec![(self, 0)];
        while let Some((node, d)) = stack.pop() {
            max_depth = max_depth.max(d);
            for child in &node.responses {
                stack.push((child, d + 1));
            }
        }
        max_depth
    }
}

/// Input record accepted by [`build_dialogue_tree`].
#[derive(Debug, Clone, PartialEq)]
pub struct StatementRecord {
    /// The text/content of the statement.
    pub statement: String,
    /// Optional speaker identifier.
    pub speaker: Option<String>,
    /// Index of the parent statement in the input list, or `None`/`-1` for root.
    pub parent: Option<i64>,
}

/// Build a dialogue tree from a flat list of statement records.
///
/// Each record carries a `statement`, an optional `speaker`, and a `parent`
/// index (`None` or negative for root).  Exactly one root must be present.
///
/// # Errors
///
/// - [`PalaverError::Validation`] if no root is found, multiple roots are
///   found, the input is empty, or a parent index is out of range.
pub fn build_dialogue_tree(statements: &[StatementRecord]) -> Result<DialogueNode, PalaverError> {
    if statements.is_empty() {
        return Err(PalaverError::Validation(
            "At least one statement is required".into(),
        ));
    }

    // A parent always comes before its replies, so each record's depth is
    // known when it is read.
    let mut parents: Vec<Option<usize>> = Vec::with_capacity(statements.len());
    let mut depths: Vec<usize> = Vec::with_capacity(statements.len());
    for (i, rec) in statements.iter().enumerate() {
        let parent = match rec.parent {
            Some(p) if p >= 0 => match usize::try_from(p) {
                Ok(pi) if pi < i => Some(pi),
                _ => {
                    return Err(PalaverError::Validation(format!(
                        "Invalid parent index {p} for statement at index {i}"
                    )))
                }
            },
            _ => None,
        };
        if parent.is_none() && i > 0 {
            return Err(PalaverError::Validation(
                "Multiple root statements found".into(),
            ));
        }
        let depth = parent.map_or(0, |pi| depths[pi] + 1);
        if depth > MAX_DEPTH {
            return Err(PalaverError::Validation(format!(
                "Reply chain is deeper than {MAX_DEPTH}"
            )));
        }
        parents.push(parent);
        depths.push(depth);
    }

    // Attach from the last record back, so a node has all of its replies
    // before it is moved into its parent.
    let mut nodes: Vec<DialogueNode> = statements
        .iter()
        .map(|r| DialogueNode::new(r.statement.clone(), r.speaker.clone()))
        .collect();
    while nodes.len() > 1 {
        let (Some(mut node), Some(Some(parent))) = (nodes.pop(), parents.pop()) else {
            break;
        };
        node.responses.reverse();
        nodes[parent].responses.push(node);
    }
    let Some(mut root) = nodes.pop() else {
        return Err(PalaverError::Validation("No root statement found".into()));
    };
    root.responses.reverse();
    Ok(root)
}

/// Find the shortest root-to-leaf path via BFS, returning owned node copies.
///
/// In palaver tradition, consensus is reached when the dialogue arrives at a
/// terminal statement that everyone can accept.  The *shortest* such path
/// represents the most efficient route to agreement.
pub fn find_consensus_path_nodes(tree: &DialogueNode) -> Vec<DialogueNode> {
    // Each entry is a node and the queue index of its parent.
    let mut queue: Vec<(&DialogueNode, usize)> = vec![(tree, 0)];
    let mut head = 0;
    while let Some(&(node, _)) = queue.get(head) {
        if node.is_leaf() {
            break;
        }
        queue.extend(node.responses.iter().map(|child| (child, head)));
        head += 1;
    }
    let mut path = Vec::new();
    while let Some(&(node, parent)) = queue.get(head) {
        path.push(node.clone());
        if head == 0 {
            break;
        }
        head = parent;
    }
    path.reverse();
    path
}

/// Convenience wrapper: same as [`find_consensus_path_nodes`] but exposes a
/// Result-typed signature consistent with the rest of the crate.
pub fn find_consensus_path(tree: &DialogueNode) -> Result<Vec<DialogueNode>, PalaverError> {
    Ok(find_consensus_path_nodes(tree))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rec(statement: &str, parent: Option<i64>) -> StatementRecord {
        StatementRecord {
            statement: statement.into(),
            speaker: None,
            parent,
        }
    }

    #[test]
    fn deep_chain_keeps_every_level() {
        // Regression: pre-0.1.1 construction dropped grandchildren, so a
        // 4-statement chain came back with depth 1 and a 2-node path.
        let stmts = vec![
            rec("root", None),
            rec("a", Some(0)),
            rec("b", Some(1)),
            rec("c", Some(2)),
        ];
        let tree = build_dialogue_tree(&stmts).unwrap();
        assert_eq!(tree.depth(), 3);
        let path = find_consensus_path_nodes(&tree);
        let names: Vec<&str> = path.iter().map(|n| n.statement.as_str()).collect();
        assert_eq!(names, vec!["root", "a", "b", "c"]);
    }

    #[test]
    fn nested_branches_and_sibling_order_preserved() {
        let stmts = vec![
            rec("root", None),
            rec("a", Some(0)),
            rec("a1", Some(1)),
            rec("a2", Some(1)),
            rec("b", Some(0)),
            rec("b1", Some(4)),
        ];
        let tree = build_dialogue_tree(&stmts).unwrap();
        assert_eq!(tree.depth(), 2);
        let child_names: Vec<&str> = tree
            .responses
            .iter()
            .map(|n| n.statement.as_str())
            .collect();
        assert_eq!(child_names, vec!["a", "b"]);
        let a_names: Vec<&str> = tree.responses[0]
            .responses
            .iter()
            .map(|n| n.statement.as_str())
            .collect();
        assert_eq!(a_names, vec!["a1", "a2"]);
        assert_eq!(tree.responses[1].responses[0].statement, "b1");
        // Shortest root-to-leaf path is depth 2 either way; BFS order
        // reaches a1 first.
        let path = find_consensus_path_nodes(&tree);
        let names: Vec<&str> = path.iter().map(|n| n.statement.as_str()).collect();
        assert_eq!(names, vec!["root", "a", "a1"]);
    }

    #[test]
    fn parent_must_precede_child() {
        let stmts = vec![rec("root", None), rec("a", Some(1))];
        assert!(build_dialogue_tree(&stmts).is_err());
    }
}
