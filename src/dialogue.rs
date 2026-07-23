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
    pub fn depth(&self) -> usize {
        if self.responses.is_empty() {
            return 0;
        }
        1 + self
            .responses
            .iter()
            .map(|r| r.depth())
            .max()
            .unwrap_or(0)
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
pub fn build_dialogue_tree(
    statements: &[StatementRecord],
) -> Result<DialogueNode, PalaverError> {
    if statements.is_empty() {
        return Err(PalaverError::Validation(
            "At least one statement is required".into(),
        ));
    }

    // Mirror the Python implementation: every statement is stored in `nodes`,
    // non-root statements are additionally attached as children of their
    // parent.  Each statement appears exactly once in the tree, attached at
    // its parent; the *canonical* copy of every node lives at its index in
    // `nodes`.  When we later return the root we extract `nodes[root_idx]`,
    // which already has all its descendants attached.
    let mut nodes: Vec<DialogueNode> = Vec::with_capacity(statements.len());
    let mut root_idx: Option<usize> = None;

    for (i, rec) in statements.iter().enumerate() {
        let node = DialogueNode::new(rec.statement.clone(), rec.speaker.clone());
        nodes.push(node);

        let parent_idx_opt = match rec.parent {
            None => None,
            Some(p) if p < 0 => None,
            Some(p) if p >= 0 => {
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
            _ => None,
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
            Some(pi) => {
                // Avoid simultaneous mutable + immutable borrows of `nodes`.
                let child = nodes[i].clone();
                nodes[pi].responses.push(child);
            }
        }
    }

    match root_idx {
        Some(idx) => Ok(nodes.into_iter().nth(idx).expect("root exists")),
        None => Err(PalaverError::Validation("No root statement found".into())),
    }
}

/// Find the shortest root-to-leaf path via BFS, returning owned node copies.
///
/// In palaver tradition, consensus is reached when the dialogue arrives at a
/// terminal statement that everyone can accept.  The *shortest* such path
/// represents the most efficient route to agreement.
pub fn find_consensus_path_nodes(tree: &DialogueNode) -> Vec<DialogueNode> {
    if tree.is_leaf() {
        return vec![tree.clone()];
    }

    let mut queue: VecDeque<Vec<DialogueNode>> = VecDeque::new();
    queue.push_back(vec![tree.clone()]);

    while let Some(path) = queue.pop_front() {
        let node = path.last().expect("non-empty");
        if node.is_leaf() {
            return path;
        }
        for child in &node.responses {
            let mut next = path.clone();
            next.push(child.clone());
            queue.push_back(next);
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
