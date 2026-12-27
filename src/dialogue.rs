//! Dialogue tree — model deliberation as a branching conversation.
//!
//! A [`DialogueNode`] is a single statement in the tree, linked to its
//! responses (children).  [`build_dialogue_tree`] constructs a tree from a
//! flat list of annotated statements, and [`find_consensus_path_nodes`] finds
//! the shortest root-to-leaf path using BFS.

use std::collections::VecDeque;

use crate::PalaverError;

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
    /// Iterative, so deep chains do not overflow the call stack.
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

    // First pass: validate parents and record child adjacency.  A parent
    // index must precede its child, so every child has a higher index than
    // its parent — that ordering is what makes the assembly below work.
    //
    // (The pre-0.1.1 implementation cloned each child into its parent at
    // insertion time; grandchildren then attached to the canonical copy in
    // the flat list rather than the clone already in the tree, silently
    // dropping every level below depth 1.)
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); statements.len()];
    let mut root_idx: Option<usize> = None;

    for (i, rec) in statements.iter().enumerate() {
        let parent_idx_opt = match rec.parent {
            None => None,
            Some(p) if p < 0 => None,
            Some(p) => {
                let pi = p as usize;
                if pi >= i {
                    // Parent must already be in the list.
                    return Err(PalaverError::Validation(format!(
                        "Invalid parent index {} for statement at index {}",
                        pi, i
                    )));
                }
                Some(pi)
            }
        };

        match parent_idx_opt {
            None => {
                if root_idx.is_some() {
                    return Err(PalaverError::Validation(
                        "Multiple root statements found".into(),
                    ));
                }
                root_idx = Some(i);
            }
            Some(pi) => children[pi].push(i),
        }
    }

    let root_idx = match root_idx {
        Some(idx) => idx,
        None => return Err(PalaverError::Validation("No root statement found".into())),
    };

    // Assembly pass, highest index first: when node `i` is built, all of
    // its children (higher indices) are already assembled in their slots,
    // so each subtree is moved — never cloned — into its parent exactly
    // once.  Sibling order matches input order.
    let mut slots: Vec<Option<DialogueNode>> = (0..statements.len()).map(|_| None).collect();
    for i in (0..statements.len()).rev() {
        let mut node = DialogueNode::new(
            statements[i].statement.clone(),
            statements[i].speaker.clone(),
        );
        node.responses = children[i]
            .iter()
            .map(|&c| slots[c].take().expect("child assembled before parent"))
            .collect();
        slots[i] = Some(node);
    }

    Ok(slots[root_idx].take().expect("root exists"))
}

/// Find the shortest root-to-leaf path via BFS, returning owned node copies.
///
/// In palaver tradition, consensus is reached when the dialogue arrives at a
/// terminal statement that everyone can accept.  The *shortest* such path
/// represents the most efficient route to agreement.
pub fn find_consensus_path_nodes(tree: &DialogueNode) -> Vec<DialogueNode> {
    // BFS over references with parent pointers; only the nodes on the
    // winning path are cloned.  (The pre-0.1.1 version queued a cloned
    // path — subtrees included — per frontier node, which is quadratic
    // in tree size on wide trees.)
    let mut visited: Vec<(&DialogueNode, Option<usize>)> = vec![(tree, None)];
    let mut queue: VecDeque<usize> = VecDeque::from([0]);

    while let Some(idx) = queue.pop_front() {
        let node = visited[idx].0;
        if node.is_leaf() {
            let mut path = Vec::new();
            let mut cur = Some(idx);
            while let Some(i) = cur {
                path.push(visited[i].0.clone());
                cur = visited[i].1;
            }
            path.reverse();
            return path;
        }
        for child in &node.responses {
            visited.push((child, Some(idx)));
            queue.push_back(visited.len() - 1);
        }
    }

    // Fallback (unreachable for a well-formed tree).
    vec![tree.clone()]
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
