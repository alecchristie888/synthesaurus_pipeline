import Dagre from '@dagrejs/dagre';
import React, { useState, useEffect } from 'react';
import { createRoot } from 'react-dom/client';
import { ReactFlow, Node, Edge, Background } from '@xyflow/react';
import '@xyflow/react/dist/style.css';

const getLayoutedElements = (nodes: Node[], edges: Edge[]) => {
  const g = new Dagre.graphlib.Graph().setDefaultEdgeLabel(() => ({}));
  g.setGraph({ rankdir: "LR" });

  edges.forEach((edge) => g.setEdge(edge.source, edge.target));
  nodes.forEach((node: any) =>
    g.setNode(node.id, {
      ...node,
      width: 200, // node.measured?.width ?? 0,
      height: 100 // node.measured?.height ?? 0,
    }),
  );

  Dagre.layout(g);

  return {
    nodes: nodes.map((node: any) => {
      const position = g.node(node.id);
      const x = position.x - (node.measured?.width ?? 0) / 2;
      const y = position.y - (node.measured?.height ?? 0) / 2;
      return { ...node, position: { x, y } };
    }),
    edges,
  };
};

export default function App() {
  const [nodes, setNodes] = useState([]);
  const [edges, setEdges] = useState([]);

  useEffect(() => {
    fetch('/api/pipeline/1')
      .then((res) => res.json())
      .then((data) => {
        const layouted = getLayoutedElements(data.nodes, data.edges);
        console.log(layouted)
        const nodes = [...layouted.nodes];
        const edges = [...layouted.edges];
        setNodes(layouted.nodes);
        setEdges(layouted.edges);
      });
  }, []);


  return (
    <div style={{ width: '100vw', height: '100vh' }}>
      <ReactFlow nodes={nodes} edges={edges}>
        <Background />
      </ReactFlow>
    </div>
  );
}

const root = createRoot(document.getElementById('root'));
root.render(<App />);
